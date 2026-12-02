#!/usr/bin/env python3
"""Run E5: layer / direction intervention for S3E."""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from run_s3e_sanity_checks import (  # noqa: E402
    as_bool,
    attach_resolved_image_paths,
    deterministic_stratified_sample,
    ensure_writable,
    load_image,
    load_jsonl,
    read_config,
    write_csv,
    write_jsonl,
)
from run_s3e_e2_behavior_latent_decoupling import (  # noqa: E402
    create_behavior_pair_labels,
    git_commit_hash,
    prompt_hash,
    validate_subset_behavior_alignment,
    write_json,
)
from run_s3e_e2b_pairwise_decision_probe import (  # noqa: E402
    ab_token_ids,
    config_hash,
    resolve_generative_model,
)
from run_s3e_e3_stress_specificity import (  # noqa: E402
    GROUP_CONDITIONS,
    build_condition_rows,
    enrich_missing_controls,
    mean,
)
from run_s3e_e4_layer_direction_structure import pc1_direction, vector_groups  # noqa: E402


def progress_enabled(args: argparse.Namespace) -> bool:
    return not getattr(args, "dry_run", False) and sys.stderr.isatty()


def format_seconds(seconds: float | None) -> str:
    if seconds is None or not math.isfinite(seconds):
        return "unknown"
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:d}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes:d}m{secs:02d}s"
    return f"{secs:d}s"


def append_progress(path: Path, phase: str, **fields: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    parts = [datetime.now(timezone.utc).isoformat(), f"status={phase}"]
    parts.extend(f"{key}={value}" for key, value in fields.items())
    with path.open("a", encoding="utf-8") as handle:
        handle.write(" ".join(parts) + "\n")


def output_paths(output_dir: Path, reports: dict[str, Any] | None = None) -> dict[str, Path]:
    reports = reports or {}
    paths = {
        "intervention_sample_manifest": output_dir / "intervention_sample_manifest.csv",
        "behavior_group_labels": output_dir / "behavior_group_labels.csv",
        "intervention_directions": output_dir / "intervention_directions.jsonl",
        "intervention_raw": output_dir / "intervention_raw.jsonl",
        "summary_by_direction": output_dir / "intervention_summary_by_direction.csv",
        "summary_by_layer": output_dir / "intervention_summary_by_layer.csv",
        "summary_by_condition": output_dir / "intervention_summary_by_condition.csv",
        "intervention_sensitivity": output_dir / "intervention_sensitivity.csv",
        "behavior_group_intervention": output_dir / "behavior_group_intervention.csv",
        "source_breakdown": output_dir / "source_breakdown.csv",
        "stress_type_breakdown": output_dir / "stress_type_breakdown.csv",
        "noop_sanity": output_dir / "noop_sanity.csv",
        "norm_safety_summary": output_dir / "norm_safety_summary.csv",
        "progress_log": output_dir / "e5_progress.log",
        "report": output_dir / "e5_layer_direction_intervention_report.md",
        "metadata": output_dir / "run_metadata.json",
    }
    if as_bool(reports.get("write_plots", False)):
        paths.update(
            {
                "plot_margin_direction": output_dir / "plots" / "margin_change_by_direction.png",
                "plot_margin_layer": output_dir / "plots" / "margin_change_by_layer.png",
                "plot_condition": output_dir / "plots" / "condition_specific_effect.png",
                "plot_choice_flip": output_dir / "plots" / "choice_flip_rate.png",
                "plot_norm": output_dir / "plots" / "norm_change.png",
                "plot_alpha": output_dir / "plots" / "effect_by_alpha.png",
            }
        )
    if as_bool(reports.get("write_latex_tables", False)):
        paths.update(
            {
                "latex_sensitivity": output_dir / "tables" / "intervention_sensitivity_latex.tex",
                "latex_layer": output_dir / "tables" / "layer_selectivity_latex.tex",
                "latex_condition": output_dir / "tables" / "condition_specificity_latex.tex",
            }
        )
    return paths


def parse_float_csv(value: str | None) -> list[float] | None:
    if not value:
        return None
    return [float(part.strip()) for part in value.split(",") if part.strip()]


def parse_csv_list(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [part.strip() for part in value.split(",") if part.strip()]


def parse_int_csv(value: str | None) -> list[int] | None:
    if not value:
        return None
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def parse_group_caps(value: str | None) -> dict[str, int] | None:
    if not value:
        return None
    caps: dict[str, int] = {}
    for part in value.split(","):
        if not part.strip():
            continue
        key, sep, raw_value = part.partition("=")
        if not sep:
            raise ValueError(f"Expected group=count in --max-samples-per-group entry: {part}")
        caps[key.strip()] = int(raw_value.strip())
    return caps


def finite_float(value: Any, default: float = 0.0) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    return numeric if math.isfinite(numeric) else default


def normalize_direction(direction: np.ndarray) -> np.ndarray:
    vec = np.asarray(direction, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vec))
    if norm <= 0:
        raise ValueError("Cannot normalize zero direction")
    return (vec / norm).astype(np.float32)


def projection_remove(
    h: np.ndarray,
    direction: np.ndarray,
    alpha: float,
    projection_offset: float = 0.0,
) -> np.ndarray:
    v = normalize_direction(direction)
    h_vec = np.asarray(h, dtype=np.float32)
    coefficient = float(np.dot(h_vec, v)) - float(projection_offset)
    return (h_vec - float(alpha) * coefficient * v).astype(np.float32)


def projection_remove_energy_matched(
    h: np.ndarray,
    direction: np.ndarray,
    alpha: float,
    *,
    projection_offset: float,
    reference_direction: np.ndarray,
    reference_projection_offset: float,
) -> np.ndarray:
    """Remove along ``direction`` using the reference projection magnitude."""

    v = normalize_direction(direction)
    v_reference = normalize_direction(reference_direction)
    h_vec = np.asarray(h, dtype=np.float32)
    coefficient = float(np.dot(h_vec, v)) - float(projection_offset)
    reference_coefficient = float(np.dot(h_vec, v_reference)) - float(
        reference_projection_offset
    )
    sign = -1.0 if coefficient < 0 else 1.0
    applied_coefficient = sign * abs(reference_coefficient)
    return (
        h_vec - float(alpha) * applied_coefficient * v
    ).astype(np.float32)


def relative_norm_change(before: float | None, after: float | None) -> float | None:
    if before is None or after is None or before <= 0:
        return None
    return float((after - before) / before)


def expected_margin(logit_a: float | None, logit_b: float | None, expected_choice: str | None) -> float | None:
    if logit_a is None or logit_b is None or expected_choice not in {"A", "B"}:
        return None
    return float(logit_a - logit_b) if expected_choice == "A" else float(logit_b - logit_a)


def predicted_choice_from_logits(logit_a: float | None, logit_b: float | None) -> str | None:
    if logit_a is None or logit_b is None:
        return None
    return "A" if float(logit_a) >= float(logit_b) else "B"


def margin_row_fields(logit_a: float | None, logit_b: float | None, expected_choice_value: str | None) -> dict[str, Any]:
    a_minus_b = None if logit_a is None or logit_b is None else float(logit_a) - float(logit_b)
    return {
        "logit_A": logit_a,
        "logit_B": logit_b,
        "A_minus_B_margin": a_minus_b,
        "expected_margin": expected_margin(logit_a, logit_b, expected_choice_value),
        "parsed_choice": predicted_choice_from_logits(logit_a, logit_b),
        "parse_status": "logit_argmax" if logit_a is not None and logit_b is not None else "invalid",
    }


def choose_records(records: list[dict[str, Any]], labels: list[dict[str, Any]], config: dict[str, Any], args: argparse.Namespace) -> list[dict[str, Any]]:
    label_map = {row["subset_id"]: row for row in labels}
    enriched = [{**row, **label_map[row["subset_id"]]} for row in records if row.get("subset_id") in label_map]
    include_groups = set(parse_csv_list(getattr(args, "include_groups", None)) or config.get("samples", {}).get("include_groups", ["strict_correct"]))
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in enriched:
        group = str(row.get("behavior_group") or "")
        if group in include_groups:
            by_group[group].append(row)
    selected: list[dict[str, Any]] = []
    caps = parse_group_caps(getattr(args, "max_samples_per_group", None)) or config.get("samples", {}).get("max_samples_per_group", {}) or {}
    seed = int(config.get("samples", {}).get("fixed_seed", config.get("seed", 42)))
    for group, rows in sorted(by_group.items()):
        cap = caps.get(group)
        if cap is not None and len(rows) > int(cap):
            rows = deterministic_stratified_sample(rows, int(cap), seed, ("source", "stress_type"))
        selected.extend(rows)
    if args.debug_max_samples and len(selected) > int(args.debug_max_samples):
        selected = deterministic_stratified_sample(selected, int(args.debug_max_samples), seed, ("source", "stress_type", "behavior_group"))
    return sorted(selected, key=lambda row: str(row.get("subset_id")))


def manifest_rows(records: list[dict[str, Any]], primary_group: str) -> list[dict[str, Any]]:
    return [
        {
            "subset_id": row.get("subset_id"),
            "source": row.get("source"),
            "stress_type": row.get("stress_type"),
            "behavior_group": row.get("behavior_group"),
            "selected_for_primary": row.get("behavior_group") == primary_group,
            "selected_for_group_analysis": True,
        }
        for row in records
    ]


def resolve_layers(config: dict[str, Any], args: argparse.Namespace) -> list[int]:
    intervention = config.get("intervention", {}) or {}
    target_layers = parse_int_csv(getattr(args, "target_layers", None))
    if target_layers is not None:
        return sorted(set(target_layers))
    if args.target_layer is not None:
        return [int(args.target_layer)]
    layers = [int(intervention.get("primary_target_layer", 25))]
    layers.extend(int(layer) for layer in intervention.get("secondary_target_layers", []) or [])
    if not args.skip_control_layers:
        layers.extend(int(layer) for layer in intervention.get("control_layers", []) or [])
    return sorted(set(layers))


def resolve_alpha_values(config: dict[str, Any], args: argparse.Namespace) -> list[float]:
    cli = parse_float_csv(args.alpha_values)
    if cli is not None:
        return cli
    return [float(value) for value in config.get("intervention", {}).get("alpha_values", [0.0, 1.0])]


def resolve_direction_types(config: dict[str, Any], args: argparse.Namespace) -> list[str]:
    cli = parse_csv_list(getattr(args, "direction_types", None))
    if cli is not None:
        return cli
    return [str(value) for value in config.get("intervention", {}).get("direction_types", ["stress_pc1", "random"])]


def resolve_random_direction_count(config: dict[str, Any], args: argparse.Namespace) -> int:
    if getattr(args, "n_random_directions", None) is not None:
        return int(args.n_random_directions)
    return int(config.get("intervention", {}).get("n_random_directions", 5))


def load_e4_vectors(config: dict[str, Any]) -> tuple[np.ndarray, list[dict[str, Any]]]:
    e4_dir = Path(config["e4_output_dir"])
    vectors_path = e4_dir / "decision_state_vectors.npy"
    metadata_path = e4_dir / "decision_state_metadata.jsonl"
    if not vectors_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(f"Missing E4 decision vectors or metadata under {e4_dir}")
    return np.load(vectors_path, mmap_mode="r"), load_jsonl(metadata_path)


def build_pc1_directions(config: dict[str, Any], layers: list[int], cfg_hash: str, args: argparse.Namespace | None = None) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    vectors, metadata = load_e4_vectors(config)
    strict_ids = {str(row["subset_id"]) for row in metadata if row.get("behavior_group") == "strict_correct"}
    rng = np.random.default_rng(int(config.get("seed", 42)))
    n_random = resolve_random_direction_count(config, args) if args is not None else int(config.get("intervention", {}).get("n_random_directions", 5))
    direction_types = set(resolve_direction_types(config, args)) if args is not None else set(config.get("intervention", {}).get("direction_types", ["stress_pc1", "random"]))
    direction_rows: list[dict[str, Any]] = []
    direction_map: dict[str, np.ndarray] = {}
    group_by_direction = {
        "stress_pc1": "structured_stress",
        "preserve_pc1": "preserve",
        "lexical_pc1": "lexical",
    }
    for layer in layers:
        reference_dim: int | None = None
        for direction_type, group_name in group_by_direction.items():
            if direction_type not in direction_types:
                continue
            matrix = vector_groups(vectors, metadata, strict_ids, group_name, layer)
            direction = pc1_direction(matrix)
            if direction is None:
                continue
            direction = normalize_direction(direction)
            reference_dim = int(direction.shape[0])
            direction_id = f"layer{layer}_{direction_type}"
            direction_map[direction_id] = direction
            direction_rows.append(
                {
                    "direction_id": direction_id,
                    "direction_type": direction_type,
                    "layer": layer,
                    "vector_dim": int(direction.shape[0]),
                    "norm": float(np.linalg.norm(direction)),
                    "source_of_direction": "e4_decision_state_vectors",
                    "split_half_overlap": None,
                    "config_hash": cfg_hash,
                }
            )
        if "random" in direction_types:
            if reference_dim is None:
                candidate = next((row for row in metadata if int(row.get("layer_id", -1)) == layer), None)
                if candidate is not None:
                    reference_dim = int(candidate.get("vector_dim") or np.asarray(vectors[int(candidate["vector_index"])]).shape[-1])
            if reference_dim is None:
                continue
            for idx in range(n_random):
                direction = normalize_direction(rng.normal(size=reference_dim).astype(np.float32))
                direction_id = f"layer{layer}_random_{idx:02d}"
                direction_map[direction_id] = direction
                direction_rows.append(
                    {
                        "direction_id": direction_id,
                        "direction_type": "random",
                        "layer": layer,
                        "vector_dim": int(direction.shape[0]),
                        "norm": float(np.linalg.norm(direction)),
                        "source_of_direction": f"random_seed_{config.get('seed', 42)}",
                        "split_half_overlap": None,
                        "config_hash": cfg_hash,
                    }
                )
    return direction_rows, direction_map


def resolve_module_attr(root: Any, path: str) -> Any | None:
    current = root
    for part in path.split("."):
        if not hasattr(current, part):
            return None
        current = getattr(current, part)
    return current


def find_transformer_layers(hf_model: Any) -> list[Any]:
    candidates = [
        "model.layers",
        "language_model.model.layers",
        "language_model.layers",
        "model.language_model.model.layers",
        "model.language_model.layers",
        "transformer.h",
        "gpt_neox.layers",
        "layers",
    ]
    for path in candidates:
        layers = resolve_module_attr(hf_model, path)
        if layers is not None and hasattr(layers, "__len__") and len(layers) > 0:
            return list(layers)
    raise RuntimeError("Could not locate transformer layer stack for intervention hook")


def module_index_for_layer(layer_id: int, n_modules: int) -> int:
    if layer_id <= 0:
        return 0
    return min(max(layer_id - 1, 0), n_modules - 1)


def prepare_model_inputs(model: Any, image: Any, prompt_text: str) -> dict[str, Any]:
    return model._prepare_inputs(image=image, text=prompt_text, add_generation_prompt=True)


def forward_logits_with_optional_intervention(
    model: Any,
    image: Any,
    prompt_text: str,
    *,
    layer_id: int | None = None,
    direction: np.ndarray | None = None,
    alpha: float = 0.0,
    projection_offset: float = 0.0,
    energy_match_reference_direction: np.ndarray | None = None,
    energy_match_reference_projection_offset: float = 0.0,
    preserve_residual_norm: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    import torch

    inputs = prepare_model_inputs(model, image, prompt_text)
    hook_handle = None
    audit: dict[str, Any] = {
        "activation_norm_before": None,
        "activation_norm_after": None,
        "projection_coefficient": None,
        "reference_projection_coefficient": None,
        "applied_projection_coefficient": None,
        "removed_vector_norm": None,
        "relative_removed_vector_norm": None,
        "hook_layer_index": None,
    }
    if direction is not None and layer_id is not None and float(alpha) != 0.0:
        layers = find_transformer_layers(model._model)
        module_index = module_index_for_layer(int(layer_id), len(layers))
        audit["hook_layer_index"] = module_index

        def hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> Any:
            hidden = output[0] if isinstance(output, tuple) else output
            if hidden.ndim != 3:
                return output
            v = torch.as_tensor(normalize_direction(direction), device=hidden.device, dtype=hidden.dtype)
            token = hidden[:, -1, :]
            before_norm = torch.linalg.vector_norm(token, dim=-1, keepdim=True).clamp_min(1e-12)
            offset = torch.as_tensor(
                float(projection_offset), device=hidden.device, dtype=hidden.dtype
            )
            coefficient = (token * v).sum(dim=-1, keepdim=True) - offset
            reference_coefficient = None
            applied_coefficient = coefficient
            if energy_match_reference_direction is not None:
                v_reference = torch.as_tensor(
                    normalize_direction(energy_match_reference_direction),
                    device=hidden.device,
                    dtype=hidden.dtype,
                )
                reference_offset = torch.as_tensor(
                    float(energy_match_reference_projection_offset),
                    device=hidden.device,
                    dtype=hidden.dtype,
                )
                reference_coefficient = (
                    (token * v_reference).sum(dim=-1, keepdim=True)
                    - reference_offset
                )
                applied_coefficient = torch.where(
                    coefficient < 0,
                    -reference_coefficient.abs(),
                    reference_coefficient.abs(),
                )
            projection = applied_coefficient * v
            new_token = token - float(alpha) * projection
            if preserve_residual_norm:
                after_norm = torch.linalg.vector_norm(new_token, dim=-1, keepdim=True).clamp_min(1e-12)
                new_token = new_token * (before_norm / after_norm)
            after_norm = torch.linalg.vector_norm(new_token, dim=-1, keepdim=True)
            hidden = hidden.clone()
            hidden[:, -1, :] = new_token
            audit["activation_norm_before"] = float(before_norm.detach().float().cpu().mean().item())
            audit["activation_norm_after"] = float(after_norm.detach().float().cpu().mean().item())
            audit["projection_coefficient"] = float(
                coefficient.detach().float().cpu().mean().item()
            )
            audit["reference_projection_coefficient"] = (
                None
                if reference_coefficient is None
                else float(
                    reference_coefficient.detach().float().cpu().mean().item()
                )
            )
            audit["applied_projection_coefficient"] = float(
                applied_coefficient.detach().float().cpu().mean().item()
            )
            removed_norm = float(alpha) * applied_coefficient.abs()
            audit["removed_vector_norm"] = float(
                removed_norm.detach().float().cpu().mean().item()
            )
            audit["relative_removed_vector_norm"] = float(
                (removed_norm / before_norm).detach().float().cpu().mean().item()
            )
            if isinstance(output, tuple):
                return (hidden, *output[1:])
            return hidden

        hook_handle = layers[module_index].register_forward_hook(hook)
    try:
        with torch.no_grad():
            outputs = model._model(**inputs)
        logits = outputs.logits[0, -1]
        if getattr(logits, "dtype", None) is not None and str(logits.dtype).endswith("bfloat16"):
            logits = logits.float()
        return {"logits": logits.detach().cpu().numpy()}, audit
    finally:
        if hook_handle is not None:
            hook_handle.remove()


def forward_logits_batch_with_optional_intervention(
    model: Any,
    images: list[Any],
    prompt_texts: list[str],
    *,
    layer_id: int | None = None,
    direction: np.ndarray | None = None,
    alpha: float = 0.0,
    projection_offset: float = 0.0,
    energy_match_reference_direction: np.ndarray | None = None,
    energy_match_reference_projection_offset: float = 0.0,
    preserve_residual_norm: bool = False,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    import torch

    inputs = prepare_model_inputs(model, images, prompt_texts)
    hook_handle = None
    audits = [
        {
            "activation_norm_before": None,
            "activation_norm_after": None,
            "projection_coefficient": None,
            "reference_projection_coefficient": None,
            "applied_projection_coefficient": None,
            "removed_vector_norm": None,
            "relative_removed_vector_norm": None,
            "hook_layer_index": None,
        }
        for _ in prompt_texts
    ]
    if direction is not None and layer_id is not None and float(alpha) != 0.0:
        layers = find_transformer_layers(model._model)
        module_index = module_index_for_layer(int(layer_id), len(layers))

        def hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> Any:
            hidden = output[0] if isinstance(output, tuple) else output
            if hidden.ndim != 3:
                return output
            v = torch.as_tensor(normalize_direction(direction), device=hidden.device, dtype=hidden.dtype)
            token = hidden[:, -1, :]
            before_norm = torch.linalg.vector_norm(token, dim=-1, keepdim=True).clamp_min(1e-12)
            offset = torch.as_tensor(
                float(projection_offset), device=hidden.device, dtype=hidden.dtype
            )
            coefficient = (token * v).sum(dim=-1, keepdim=True) - offset
            reference_coefficient = None
            applied_coefficient = coefficient
            if energy_match_reference_direction is not None:
                v_reference = torch.as_tensor(
                    normalize_direction(energy_match_reference_direction),
                    device=hidden.device,
                    dtype=hidden.dtype,
                )
                reference_offset = torch.as_tensor(
                    float(energy_match_reference_projection_offset),
                    device=hidden.device,
                    dtype=hidden.dtype,
                )
                reference_coefficient = (
                    (token * v_reference).sum(dim=-1, keepdim=True)
                    - reference_offset
                )
                applied_coefficient = torch.where(
                    coefficient < 0,
                    -reference_coefficient.abs(),
                    reference_coefficient.abs(),
                )
            projection = applied_coefficient * v
            new_token = token - float(alpha) * projection
            if preserve_residual_norm:
                after_norm = torch.linalg.vector_norm(new_token, dim=-1, keepdim=True).clamp_min(1e-12)
                new_token = new_token * (before_norm / after_norm)
            after_norm = torch.linalg.vector_norm(new_token, dim=-1, keepdim=True)
            hidden = hidden.clone()
            hidden[:, -1, :] = new_token
            before_values = before_norm.detach().float().cpu().reshape(-1).tolist()
            after_values = after_norm.detach().float().cpu().reshape(-1).tolist()
            coefficient_values = (
                coefficient.detach().float().cpu().reshape(-1).tolist()
            )
            applied_values = (
                applied_coefficient.detach().float().cpu().reshape(-1).tolist()
            )
            reference_values = (
                None
                if reference_coefficient is None
                else reference_coefficient.detach()
                .float()
                .cpu()
                .reshape(-1)
                .tolist()
            )
            removed_values = (
                (float(alpha) * applied_coefficient.abs())
                .detach()
                .float()
                .cpu()
                .reshape(-1)
                .tolist()
            )
            relative_removed_values = (
                (float(alpha) * applied_coefficient.abs() / before_norm)
                .detach()
                .float()
                .cpu()
                .reshape(-1)
                .tolist()
            )
            for idx, audit in enumerate(audits):
                audit["activation_norm_before"] = float(before_values[idx]) if idx < len(before_values) else None
                audit["activation_norm_after"] = float(after_values[idx]) if idx < len(after_values) else None
                audit["projection_coefficient"] = (
                    float(coefficient_values[idx])
                    if idx < len(coefficient_values)
                    else None
                )
                audit["reference_projection_coefficient"] = (
                    None
                    if reference_values is None or idx >= len(reference_values)
                    else float(reference_values[idx])
                )
                audit["applied_projection_coefficient"] = (
                    float(applied_values[idx])
                    if idx < len(applied_values)
                    else None
                )
                audit["removed_vector_norm"] = (
                    float(removed_values[idx])
                    if idx < len(removed_values)
                    else None
                )
                audit["relative_removed_vector_norm"] = (
                    float(relative_removed_values[idx])
                    if idx < len(relative_removed_values)
                    else None
                )
                audit["hook_layer_index"] = module_index
            if isinstance(output, tuple):
                return (hidden, *output[1:])
            return hidden

        hook_handle = layers[module_index].register_forward_hook(hook)
    try:
        with torch.no_grad():
            outputs = model._model(**inputs)
        logits = outputs.logits[:, -1, :]
        if getattr(logits, "dtype", None) is not None and str(logits.dtype).endswith("bfloat16"):
            logits = logits.float()
        return logits.detach().cpu().numpy(), audits
    finally:
        if hook_handle is not None:
            hook_handle.remove()


def logits_for_ab(logits: np.ndarray | None, a_id: int | None, b_id: int | None) -> tuple[float | None, float | None]:
    if logits is None or a_id is None or b_id is None:
        return None, None
    return float(logits[int(a_id)]), float(logits[int(b_id)])


def baseline_key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row["subset_id"]), str(row["condition_name"])


def batched(items: list[Any], batch_size: int) -> Iterable[list[Any]]:
    for start in range(0, len(items), max(1, int(batch_size))):
        yield items[start : start + max(1, int(batch_size))]


def prompt_rows_for_direction(
    prompt_rows: list[dict[str, Any]],
    direction_row: dict[str, Any],
) -> list[dict[str, Any]]:
    """Restrict a matching-order direction to prompts from the same order."""

    matching_order = direction_row.get("matching_order")
    if matching_order is None:
        return prompt_rows
    suffix = f"_{matching_order}"
    matched = [
        row
        for row in prompt_rows
        if str(row.get("condition_name", "")).endswith(suffix)
    ]
    if not matched:
        raise ValueError(
            f"Direction {direction_row.get('direction_id')} is restricted to "
            f"{matching_order!r}, but no matching prompts were built"
        )
    return matched


def resolve_batch_size(config: dict[str, Any], args: argparse.Namespace) -> int:
    if getattr(args, "batch_size", None) is not None:
        return max(1, int(args.batch_size))
    return max(1, int(config.get("intervention", {}).get("batch_size", 1)))


def make_intervention_row(
    prompt_row: dict[str, Any],
    baseline: dict[str, Any],
    intervened: dict[str, Any],
    audit: dict[str, Any],
    direction_row: dict[str, Any],
    alpha: float,
    model_cfg: dict[str, Any],
    config: dict[str, Any],
    cfg_hash: str,
    a_id: int | None,
    b_id: int | None,
    token_warning: str,
) -> dict[str, Any]:
    return {
        "subset_id": prompt_row.get("subset_id"),
        "original_sample_id": prompt_row.get("original_sample_id"),
        "source": prompt_row.get("source"),
        "stress_type": prompt_row.get("stress_type"),
        "behavior_group": prompt_row.get("behavior_group"),
        "condition_name": prompt_row.get("condition_name"),
        "caption_A_type": prompt_row.get("caption_A_type") or prompt_row.get("semantic_label_A"),
        "caption_B_type": prompt_row.get("caption_B_type") or prompt_row.get("semantic_label_B"),
        "image_id": prompt_row.get("image_id"),
        "image_path": prompt_row.get("image_path"),
        "model_alias": model_cfg.get("model_alias"),
        "adapter_type": model_cfg.get("adapter_type", "generative_mllm"),
        "prompt_version": prompt_row.get("prompt_version"),
        "prompt_hash": prompt_row.get("prompt_hash") or prompt_hash(str(prompt_row.get("prompt_text") or "")),
        "config_hash": cfg_hash,
        "target_layer": int(direction_row["layer"]),
        "direction_type": direction_row.get("direction_type"),
        "direction_id": direction_row.get("direction_id"),
        "direction_order": direction_row.get("matching_order"),
        "projection_offset": direction_row.get("projection_offset", 0.0),
        "projection_center": direction_row.get("projection_center", "origin"),
        "intervention_mode": direction_row.get(
            "intervention_mode", "projection_removal"
        ),
        "energy_match_reference_direction_id": direction_row.get(
            "energy_match_reference_direction_id"
        ),
        "alpha": float(alpha),
        "intervention_type": config.get("intervention", {}).get("intervention_type", "projection_removal"),
        "baseline_raw_output": "",
        "intervened_raw_output": "",
        "baseline_parsed_choice": baseline.get("parsed_choice"),
        "intervened_parsed_choice": intervened.get("parsed_choice"),
        "baseline_parse_status": baseline.get("parse_status"),
        "intervened_parse_status": intervened.get("parse_status"),
        "changed_choice": baseline.get("parsed_choice") != intervened.get("parsed_choice"),
        "baseline_logit_A": baseline.get("logit_A"),
        "baseline_logit_B": baseline.get("logit_B"),
        "intervened_logit_A": intervened.get("logit_A"),
        "intervened_logit_B": intervened.get("logit_B"),
        "baseline_A_minus_B_margin": baseline.get("A_minus_B_margin"),
        "intervened_A_minus_B_margin": intervened.get("A_minus_B_margin"),
        "delta_A_minus_B_margin": None if baseline.get("A_minus_B_margin") is None or intervened.get("A_minus_B_margin") is None else intervened["A_minus_B_margin"] - baseline["A_minus_B_margin"],
        "expected_choice": prompt_row.get("expected_choice"),
        "baseline_expected_margin": baseline.get("expected_margin"),
        "intervened_expected_margin": intervened.get("expected_margin"),
        "delta_expected_margin": None if baseline.get("expected_margin") is None or intervened.get("expected_margin") is None else intervened["expected_margin"] - baseline["expected_margin"],
        "activation_norm_before": audit.get("activation_norm_before"),
        "activation_norm_after": audit.get("activation_norm_after"),
        "relative_norm_change": relative_norm_change(audit.get("activation_norm_before"), audit.get("activation_norm_after")),
        "projection_coefficient": audit.get("projection_coefficient"),
        "reference_projection_coefficient": audit.get(
            "reference_projection_coefficient"
        ),
        "applied_projection_coefficient": audit.get(
            "applied_projection_coefficient"
        ),
        "removed_vector_norm": audit.get("removed_vector_norm"),
        "relative_removed_vector_norm": audit.get(
            "relative_removed_vector_norm"
        ),
        "a_token_id": a_id,
        "b_token_id": b_id,
        "tokenizer_warning": token_warning,
        "hook_layer_index": audit.get("hook_layer_index"),
    }


def run_interventions(
    prompt_rows: list[dict[str, Any]],
    direction_rows: list[dict[str, Any]],
    direction_map: dict[str, np.ndarray],
    config: dict[str, Any],
    args: argparse.Namespace,
    cfg_hash: str,
    progress_path: Path | None = None,
    checkpoint_path: Path | None = None,
) -> list[dict[str, Any]]:
    if args.dry_run:
        return []
    model_cfg = dict(config.get("model", {}) or {})
    if args.model_alias:
        model_cfg["model_alias"] = args.model_alias
    model = resolve_generative_model(model_cfg)
    model.load()
    a_id, b_id, token_warning = ab_token_ids(model)
    alpha_values = resolve_alpha_values(config, args)
    preserve_norm = as_bool(config.get("intervention", {}).get("preserve_residual_norm", False))
    baseline_cache: dict[tuple[str, str], dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    direction_prompt_rows = {
        str(row["direction_id"]): prompt_rows_for_direction(prompt_rows, row)
        for row in direction_rows
    }
    total = sum(
        len(direction_prompt_rows[str(direction_row["direction_id"])]) * len(alpha_values)
        for direction_row in direction_rows
    )
    total_forward_passes = len(prompt_rows) + sum(
        len(direction_prompt_rows[str(direction_row["direction_id"])])
        * sum(float(alpha) != 0.0 for alpha in alpha_values)
        for direction_row in direction_rows
    )
    batch_size = resolve_batch_size(config, args)
    progress_every = max(1, int(config.get("progress", {}).get("log_every_prompts", 5)))
    start_time = time.monotonic()
    if progress_path is not None:
        progress_path.parent.mkdir(parents=True, exist_ok=True)
        progress_path.write_text("", encoding="utf-8")
        append_progress(
            progress_path,
            "started",
            prompts_total=len(prompt_rows),
            directions=len(direction_rows),
            alphas=len(alpha_values),
            rows_total=total,
            estimated_forward_passes=total_forward_passes,
            batch_size=batch_size,
        )
    checkpoint_handle = None
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_handle = checkpoint_path.open("w", encoding="utf-8")

    baseline_batches = list(batched(prompt_rows, batch_size))
    for baseline_batch_index, batch in enumerate(
        tqdm(baseline_batches, desc="E5 baselines", unit="batch", disable=not progress_enabled(args)),
        start=1,
    ):
        images = [load_image(row["image_path"]) for row in batch]
        prompts = [str(row["prompt_text"]) for row in batch]
        logits_matrix, _ = forward_logits_batch_with_optional_intervention(model, images, prompts)
        for row, logits in zip(batch, logits_matrix, strict=True):
            logit_a, logit_b = logits_for_ab(logits, a_id, b_id)
            baseline_cache[baseline_key(row)] = margin_row_fields(logit_a, logit_b, row.get("expected_choice"))
        if progress_path is not None and (
            baseline_batch_index % progress_every == 0 or baseline_batch_index == len(baseline_batches)
        ):
            elapsed = time.monotonic() - start_time
            rate = baseline_batch_index / elapsed if elapsed > 0 else 0.0
            eta = (len(baseline_batches) - baseline_batch_index) / rate if rate > 0 else None
            append_progress(
                progress_path,
                "baselines_running" if baseline_batch_index < len(baseline_batches) else "baselines_done",
                baseline_batches=f"{baseline_batch_index}/{len(baseline_batches)}",
                cached=len(baseline_cache),
                rate=f"{rate:.4f}_batch_per_s",
                elapsed=format_seconds(elapsed),
                eta=format_seconds(eta),
            )
    if progress_path is not None:
        append_progress(progress_path, "baselines_done", prompts=len(prompt_rows), cached=len(baseline_cache))

    run_units = [(direction_row, alpha) for direction_row in direction_rows for alpha in alpha_values]
    completed_units = 0
    try:
        for direction_row, alpha in tqdm(run_units, desc="E5 direction/alpha", unit="unit", disable=not progress_enabled(args)):
            direction = direction_map[direction_row["direction_id"]]
            unit_prompt_rows = direction_prompt_rows[str(direction_row["direction_id"])]
            unit_batches = list(batched(unit_prompt_rows, batch_size))
            for unit_batch_index, batch in enumerate(unit_batches, start=1):
                if float(alpha) == 0.0:
                    intervened_batch = [dict(baseline_cache[baseline_key(prompt_row)]) for prompt_row in batch]
                    audits = [
                        {
                            "activation_norm_before": None,
                            "activation_norm_after": None,
                            "projection_coefficient": None,
                            "reference_projection_coefficient": None,
                            "applied_projection_coefficient": None,
                            "removed_vector_norm": 0.0,
                            "relative_removed_vector_norm": 0.0,
                            "hook_layer_index": None,
                        }
                        for _ in batch
                    ]
                else:
                    images = [load_image(row["image_path"]) for row in batch]
                    prompts = [str(row["prompt_text"]) for row in batch]
                    logits_matrix, audits = forward_logits_batch_with_optional_intervention(
                        model,
                        images,
                        prompts,
                        layer_id=int(direction_row["layer"]),
                        direction=direction,
                        alpha=float(alpha),
                        projection_offset=float(
                            direction_row.get("projection_offset", 0.0)
                        ),
                        energy_match_reference_direction=(
                            None
                            if direction_row.get(
                                "energy_match_reference_direction_id"
                            )
                            is None
                            else direction_map[
                                str(
                                    direction_row[
                                        "energy_match_reference_direction_id"
                                    ]
                                )
                            ]
                        ),
                        energy_match_reference_projection_offset=float(
                            direction_row.get(
                                "energy_match_reference_projection_offset",
                                0.0,
                            )
                        ),
                        preserve_residual_norm=preserve_norm,
                    )
                    intervened_batch = []
                    for prompt_row, logits in zip(batch, logits_matrix, strict=True):
                        logit_a, logit_b = logits_for_ab(logits, a_id, b_id)
                        intervened_batch.append(margin_row_fields(logit_a, logit_b, prompt_row.get("expected_choice")))
                for prompt_row, intervened, audit in zip(batch, intervened_batch, audits, strict=True):
                    baseline = baseline_cache[baseline_key(prompt_row)]
                    row = make_intervention_row(
                        prompt_row,
                        baseline,
                        intervened,
                        audit,
                        direction_row,
                        float(alpha),
                        model_cfg,
                        config,
                        cfg_hash,
                        a_id,
                        b_id,
                        token_warning,
                    )
                    rows.append(row)
                    if checkpoint_handle is not None:
                        checkpoint_handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
                if progress_path is not None and (
                    unit_batch_index % max(progress_every * 10, 25) == 0 or unit_batch_index == len(unit_batches)
                ):
                    elapsed = time.monotonic() - start_time
                    unit_rate = unit_batch_index / elapsed if elapsed > 0 else 0.0
                    append_progress(
                        progress_path,
                        "unit_running",
                        unit=f"{completed_units + 1}/{len(run_units)}",
                        unit_batches=f"{unit_batch_index}/{len(unit_batches)}",
                        rows=len(rows),
                        rows_total=total,
                        elapsed=format_seconds(elapsed),
                        layer=direction_row.get("layer"),
                        direction=direction_row.get("direction_type"),
                        alpha=alpha,
                        unit_rate=f"{unit_rate:.4f}_batch_per_s",
                    )
            if checkpoint_handle is not None:
                checkpoint_handle.flush()
            completed_units += 1
            if progress_path is not None and (completed_units % progress_every == 0 or completed_units == len(run_units)):
                elapsed = time.monotonic() - start_time
                rate = completed_units / elapsed if elapsed > 0 else 0.0
                eta = (len(run_units) - completed_units) / rate if rate > 0 else None
                append_progress(
                    progress_path,
                    "running" if completed_units < len(run_units) else "interventions_complete",
                    units=f"{completed_units}/{len(run_units)}",
                    pct=f"{100.0 * completed_units / len(run_units):.2f}" if run_units else "100.00",
                    rows=len(rows),
                    rows_total=total,
                    rate=f"{rate:.4f}_direction_alpha_per_s",
                    elapsed=format_seconds(elapsed),
                    eta=format_seconds(eta),
                    layer=direction_row.get("layer"),
                    direction=direction_row.get("direction_type"),
                    alpha=alpha,
                )
            if len(rows) % 200 == 0:
                gc.collect()
    finally:
        if checkpoint_handle is not None:
            checkpoint_handle.close()
    if progress_path is not None:
        append_progress(progress_path, "closed", units=f"{len(run_units)}/{len(run_units)}", rows=len(rows), rows_total=total)
    return rows


def group_rows(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row.get(key) for key in keys)].append(row)
    out = []
    for group_key, items in sorted(grouped.items(), key=lambda item: str(item[0])):
        result = {key: value for key, value in zip(keys, group_key, strict=True)}
        stress_items = [row for row in items if str(row.get("condition_name", "")).startswith("structured_stress")]
        preserve_items = [row for row in items if str(row.get("condition_name", "")).startswith("preserve")]
        lexical_items = [row for row in items if str(row.get("condition_name", "")).startswith("lexical")]
        result.update(
            {
                "n_rows": len(items),
                "mean_delta_expected_margin": mean(row.get("delta_expected_margin") for row in items),
                "mean_abs_delta_expected_margin": mean(abs(finite_float(row.get("delta_expected_margin"))) for row in items if row.get("delta_expected_margin") is not None),
                "mean_delta_A_minus_B_margin": mean(row.get("delta_A_minus_B_margin") for row in items),
                "choice_flip_rate": mean(bool(row.get("changed_choice")) for row in items),
                "parse_rate": mean(row.get("intervened_parse_status") in {"valid", "logit_argmax"} for row in items),
                "mean_relative_norm_change": mean(row.get("relative_norm_change") for row in items),
                "max_relative_norm_change": max((finite_float(row.get("relative_norm_change"), -math.inf) for row in items), default=None),
                "stress_condition_effect": mean(row.get("delta_expected_margin") for row in stress_items),
                "preserve_condition_effect": mean(row.get("delta_A_minus_B_margin") for row in preserve_items),
                "lexical_condition_effect": mean(row.get("delta_A_minus_B_margin") for row in lexical_items),
            }
        )
        out.append(result)
    return out


def noop_sanity(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    noop = [row for row in rows if float(row.get("alpha", -1)) == 0.0]
    finite_norms = [finite_float(row.get("relative_norm_change"), math.nan) for row in noop]
    finite_norms = [value for value in finite_norms if math.isfinite(value)]
    return [
        {
            "alpha": 0.0,
            "n_rows": len(noop),
            "choice_change_rate": mean(bool(row.get("changed_choice")) for row in noop),
            "margin_change_mean": mean(row.get("delta_A_minus_B_margin") for row in noop),
            "margin_change_abs_mean": mean(abs(finite_float(row.get("delta_A_minus_B_margin"))) for row in noop),
            "relative_norm_change_mean": mean(row.get("relative_norm_change") for row in noop),
            "relative_norm_change_max": max(finite_norms) if finite_norms else None,
        }
    ]


def norm_safety(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return group_rows(rows, ("target_layer", "direction_type", "alpha"))


def sensitivity_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_layer_alpha: dict[tuple[Any, Any], dict[str, float | None]] = defaultdict(dict)
    for row in group_rows(rows, ("target_layer", "direction_type", "alpha")):
        by_layer_alpha[(row.get("target_layer"), row.get("alpha"))][str(row.get("direction_type"))] = row.get("mean_abs_delta_expected_margin")
    out = []
    for (layer, alpha), values in sorted(by_layer_alpha.items(), key=lambda item: str(item[0])):
        stress = values.get("stress_pc1")
        random = values.get("random")
        preserve = values.get("preserve_pc1")
        lexical = values.get("lexical_pc1")
        out.append(
            {
                "target_layer": layer,
                "alpha": alpha,
                "stress_pc1_effect": stress,
                "random_effect": random,
                "preserve_pc1_effect": preserve,
                "lexical_pc1_effect": lexical,
                "stress_minus_random": None if stress is None or random is None else stress - random,
                "stress_minus_preserve_pc1": None if stress is None or preserve is None else stress - preserve,
                "stress_minus_lexical_pc1": None if stress is None or lexical is None else stress - lexical,
            }
        )
    return out


def determine_status(noop: list[dict[str, Any]], sensitivity: list[dict[str, Any]], norm_rows: list[dict[str, Any]], config: dict[str, Any]) -> str:
    warnings = config.get("warnings", {}) or {}
    noop_change = finite_float(noop[0].get("choice_change_rate") if noop else None)
    noop_margin = finite_float(noop[0].get("margin_change_abs_mean") if noop else None)
    max_norm = max((finite_float(row.get("max_relative_norm_change"), -math.inf) for row in norm_rows), default=0.0)
    best_sensitivity = max((finite_float(row.get("stress_minus_random"), -math.inf) for row in sensitivity if float(row.get("alpha", 0.0)) > 0), default=-math.inf)
    if noop_change > float(warnings.get("max_noop_choice_change_rate", 0.02)) or noop_margin > float(warnings.get("max_noop_margin_change_abs", 1e-5)):
        return "FAIL"
    if best_sensitivity > 0 and max_norm <= float(warnings.get("max_mean_relative_norm_change", 0.30)):
        return "PASS"
    if best_sensitivity > 0:
        return "PASS_WITH_WARNINGS"
    return "FAIL"


def write_report(path: Path, config: dict[str, Any], counts: Counter[str], noop: list[dict[str, Any]], direction_summary: list[dict[str, Any]], layer_summary: list[dict[str, Any]], condition_summary: list[dict[str, Any]], sensitivity: list[dict[str, Any]], status: str) -> None:
    best_sens = max(sensitivity, key=lambda row: finite_float(row.get("stress_minus_random"), -math.inf), default={})
    lines = [
        "# E5 Layer / Direction Intervention Report",
        "",
        "## Overview",
        "",
        f"- model: `{config.get('model', {}).get('model_alias')}`",
        f"- subset: `{config.get('subset_path')}`",
        f"- E4 direction source: `{config.get('e4_output_dir')}`",
        f"- primary layer: `{config.get('intervention', {}).get('primary_target_layer')}`",
        f"- secondary layers: `{config.get('intervention', {}).get('secondary_target_layers')}`",
        f"- control layers: `{config.get('intervention', {}).get('control_layers')}`",
        f"- alpha values: `{config.get('intervention', {}).get('alpha_values')}`",
        "",
        "## Samples",
        "",
        f"- strict_correct: `{counts.get('strict_correct', 0)}`",
        f"- one_side_correct: `{counts.get('one_side_correct', 0)}`",
        f"- both_wrong: `{counts.get('both_wrong', 0)}`",
        "",
        "## No-op Sanity",
        "",
        f"- choice change rate: `{noop[0].get('choice_change_rate') if noop else None}`",
        f"- margin change abs mean: `{noop[0].get('margin_change_abs_mean') if noop else None}`",
        f"- relative norm change mean: `{noop[0].get('relative_norm_change_mean') if noop else None}`",
        "",
        "## Intervention Sensitivity",
        "",
        f"- best layer: `{best_sens.get('target_layer')}`",
        f"- best alpha: `{best_sens.get('alpha')}`",
        f"- stress minus random: `{best_sens.get('stress_minus_random')}`",
        f"- stress minus preserve PC1: `{best_sens.get('stress_minus_preserve_pc1')}`",
        f"- stress minus lexical PC1: `{best_sens.get('stress_minus_lexical_pc1')}`",
        "",
        "## Decision",
        "",
        f"`{status}`",
        "",
        "## Recommended Next Step",
        "",
        "If E5 passes, begin cross-model expansion using the validated S3E pipeline.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_plots(paths: dict[str, Path], direction_summary: list[dict[str, Any]], layer_summary: list[dict[str, Any]], condition_summary: list[dict[str, Any]]) -> None:
    if "plot_margin_direction" not in paths:
        return
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    for key, rows, x_field, y_field, out_path in [
        ("direction", direction_summary, "direction_type", "mean_abs_delta_expected_margin", paths["plot_margin_direction"]),
        ("layer", layer_summary, "target_layer", "mean_abs_delta_expected_margin", paths["plot_margin_layer"]),
        ("condition", condition_summary, "condition_name", "mean_abs_delta_expected_margin", paths["plot_condition"]),
    ]:
        if not rows:
            continue
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.figure(figsize=(8, 4))
        plt.bar([str(row.get(x_field)) for row in rows], [finite_float(row.get(y_field)) for row in rows])
        plt.xticks(rotation=45, ha="right")
        plt.ylabel(y_field)
        plt.tight_layout()
        plt.savefig(out_path, dpi=160)
        plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--debug-max-samples", type=int)
    parser.add_argument("--include-groups", help="Comma-separated behavior groups to include, e.g. strict_correct.")
    parser.add_argument("--max-samples-per-group", help="Comma-separated group caps, e.g. strict_correct=500,one_side_correct=100.")
    parser.add_argument("--target-layer", type=int)
    parser.add_argument("--target-layers", help="Comma-separated target layers, e.g. 25,35.")
    parser.add_argument("--alpha-values")
    parser.add_argument("--direction-types", help="Comma-separated direction types, e.g. stress_pc1,preserve_pc1,lexical_pc1,random.")
    parser.add_argument("--n-random-directions", type=int)
    parser.add_argument("--conditions", help="Comma-separated condition names to run.")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--resume-raw", action="store_true", help="Reuse existing intervention_raw.jsonl and rerun summaries/reports.")
    parser.add_argument("--skip-control-layers", action="store_true")
    parser.add_argument("--skip-lexical", action="store_true")
    parser.add_argument("--model-alias")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config)
    config = read_config(config_path)
    if args.model_alias:
        config.setdefault("model", {})["model_alias"] = args.model_alias
    if args.skip_lexical:
        config["conditions"]["lexical_original"]["enabled"] = False
        config["conditions"]["lexical_swapped"]["enabled"] = False
    requested_conditions = parse_csv_list(args.conditions)
    if requested_conditions is not None:
        requested = set(requested_conditions)
        for name, condition_cfg in config.get("conditions", {}).items():
            condition_cfg["enabled"] = name in requested
    output_dir = Path(config["output_dir"])
    paths = output_paths(output_dir, config.get("reports", {}))
    overwrite = args.overwrite or as_bool(config.get("overwrite", False))
    ensure_writable(paths, overwrite, args.dry_run)
    cfg_hash = config_hash(config)

    subset = attach_resolved_image_paths(load_jsonl(Path(config["subset_path"])), config)
    behavior = load_jsonl(Path(config["e1_behavior_path"]))
    validate_subset_behavior_alignment(subset, behavior, True)
    labels = create_behavior_pair_labels(behavior)
    records = choose_records(subset, labels, config, args)
    records, generated_controls = enrich_missing_controls(records, config)
    prompt_rows = build_condition_rows(records, config)
    layers = resolve_layers(config, args)
    direction_rows, direction_map = build_pc1_directions(config, layers, cfg_hash, args)
    if args.resume_raw:
        if not paths["intervention_raw"].exists():
            raise FileNotFoundError(f"Cannot resume E5 raw rows; missing {paths['intervention_raw']}")
        raw_rows = load_jsonl(paths["intervention_raw"])
        append_progress(paths["progress_log"], "resumed_raw", raw_rows=len(raw_rows))
    else:
        raw_rows = run_interventions(
            prompt_rows,
            direction_rows,
            direction_map,
            config,
            args,
            cfg_hash,
            paths["progress_log"],
            paths["intervention_raw"] if not args.dry_run else None,
        )
    append_progress(paths["progress_log"], "summaries_started", raw_rows=len(raw_rows))
    label_rows = [{key: row.get(key) for key in ("subset_id", "original_correct", "swapped_correct", "strict_swap_robust_correct", "one_side_correct", "both_wrong", "avg_pair_correct", "behavior_group")} for row in labels if row.get("subset_id") in {record["subset_id"] for record in records}]
    counts = Counter(row.get("behavior_group") for row in records)

    direction_summary = group_rows(raw_rows, ("direction_type", "alpha"))
    layer_summary = group_rows(raw_rows, ("target_layer", "alpha"))
    condition_summary = group_rows(raw_rows, ("condition_name", "direction_type", "alpha"))
    sensitivity = sensitivity_rows(raw_rows)
    behavior_group_summary = group_rows(raw_rows, ("behavior_group", "direction_type", "alpha"))
    source_rows = group_rows(raw_rows, ("source", "direction_type", "alpha"))
    stress_type_rows = group_rows(raw_rows, ("stress_type", "direction_type", "alpha"))
    noop = noop_sanity(raw_rows)
    norm_rows = norm_safety(raw_rows)
    status = determine_status(noop, sensitivity, norm_rows, config) if raw_rows else "SKIPPED"
    append_progress(paths["progress_log"], "summaries_done", status=status)

    if not args.dry_run:
        append_progress(paths["progress_log"], "writing_outputs_started", status=status)
        write_csv(paths["intervention_sample_manifest"], manifest_rows(records, config.get("samples", {}).get("primary_group", "strict_correct")))
        write_csv(paths["behavior_group_labels"], label_rows)
        write_jsonl(paths["intervention_directions"], direction_rows)
        if args.resume_raw or not paths["intervention_raw"].exists():
            write_jsonl(paths["intervention_raw"], raw_rows)
        write_csv(paths["summary_by_direction"], direction_summary)
        write_csv(paths["summary_by_layer"], layer_summary)
        write_csv(paths["summary_by_condition"], condition_summary)
        write_csv(paths["intervention_sensitivity"], sensitivity)
        write_csv(paths["behavior_group_intervention"], behavior_group_summary)
        write_csv(paths["source_breakdown"], source_rows)
        write_csv(paths["stress_type_breakdown"], stress_type_rows)
        write_csv(paths["noop_sanity"], noop)
        write_csv(paths["norm_safety_summary"], norm_rows)
        write_report(paths["report"], config, counts, noop, direction_summary, layer_summary, condition_summary, sensitivity, status)
        write_plots(paths, direction_summary, layer_summary, condition_summary)
        write_json(
            paths["metadata"],
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "git_commit": git_commit_hash(),
                "config_path": str(config_path),
                "config_hash": cfg_hash,
                "config": config,
                "subset_path": config.get("subset_path"),
                "e1_behavior_path": config.get("e1_behavior_path"),
                "e3_output_dir": config.get("e3_output_dir"),
                "e4_output_dir": config.get("e4_output_dir"),
                "model_alias": config.get("model", {}).get("model_alias"),
                "adapter_type": config.get("model", {}).get("adapter_type"),
                "seed": config.get("seed"),
                "prompt_version": config.get("probe", {}).get("prompt_version"),
                "representation_site": config.get("probe", {}).get("representation_site"),
                "target_layers": layers,
                "direction_types": sorted({row.get("direction_type") for row in direction_rows}),
                "alpha_values": resolve_alpha_values(config, args),
                "cli_direction_types": resolve_direction_types(config, args),
                "n_random_directions": resolve_random_direction_count(config, args),
                "batch_size": resolve_batch_size(config, args),
                "enabled_conditions": [name for name, cfg in config.get("conditions", {}).items() if as_bool(cfg.get("enabled", True))],
                "sample_counts": dict(counts),
                "include_groups": parse_csv_list(getattr(args, "include_groups", None)) or config.get("samples", {}).get("include_groups"),
                "max_samples_per_group": parse_group_caps(getattr(args, "max_samples_per_group", None)) or config.get("samples", {}).get("max_samples_per_group"),
                "generated_control_count": len(generated_controls),
                "output_paths": {key: str(value) for key, value in paths.items()},
                "status": status,
            },
        )
        append_progress(paths["progress_log"], "completed", status=status)

    best_sens = max(sensitivity, key=lambda row: finite_float(row.get("stress_minus_random"), -math.inf), default={})
    primary_layer = int(config.get("intervention", {}).get("primary_target_layer", 25))
    layer25 = next((row for row in layer_summary if int(row.get("target_layer", -1)) == primary_layer and float(row.get("alpha", -1)) == max(resolve_alpha_values(config, args))), {})
    layer35 = next((row for row in layer_summary if int(row.get("target_layer", -1)) == 35 and float(row.get("alpha", -1)) == max(resolve_alpha_values(config, args))), {})
    early = next((row for row in layer_summary if int(row.get("target_layer", -1)) in {0, 10, 20} and float(row.get("alpha", -1)) == max(resolve_alpha_values(config, args))), {})
    print("E5 Layer / Direction Intervention completed.")
    print("\nModel:")
    print(config.get("model", {}).get("model_alias"))
    print("\nSamples:")
    print(f"- strict_correct: {counts.get('strict_correct', 0)}")
    print(f"- one_side_correct: {counts.get('one_side_correct', 0)}")
    print(f"- both_wrong: {counts.get('both_wrong', 0)}")
    print("\nNo-op:")
    print(f"- choice_change_rate: {noop[0].get('choice_change_rate') if noop else None}")
    print(f"- margin_change_mean: {noop[0].get('margin_change_mean') if noop else None}")
    print(f"- relative_norm_change: {noop[0].get('relative_norm_change_mean') if noop else None}")
    print("\nDirection effects:")
    for dtype in ["stress_pc1", "preserve_pc1", "lexical_pc1", "random"]:
        row = next((item for item in direction_summary if item.get("direction_type") == dtype and float(item.get("alpha", -1)) == max(resolve_alpha_values(config, args))), {})
        print(f"- {dtype}_margin_change: {row.get('mean_abs_delta_expected_margin')}")
    print("\nIntervention sensitivity:")
    print(f"- stress_minus_random: {best_sens.get('stress_minus_random')}")
    print(f"- stress_minus_preserve_pc1: {best_sens.get('stress_minus_preserve_pc1')}")
    print(f"- stress_minus_lexical_pc1: {best_sens.get('stress_minus_lexical_pc1')}")
    print("\nLayer effects:")
    print(f"- layer25_effect: {layer25.get('mean_abs_delta_expected_margin')}")
    print(f"- layer35_effect: {layer35.get('mean_abs_delta_expected_margin')}")
    print(f"- early_layer_effect: {early.get('mean_abs_delta_expected_margin')}")
    print("\nCondition specificity:")
    stress_effect = mean(row.get("stress_condition_effect") for row in condition_summary)
    preserve_effect = mean(row.get("preserve_condition_effect") for row in condition_summary)
    lexical_effect = mean(row.get("lexical_condition_effect") for row in condition_summary)
    print(f"- stress_condition_effect: {stress_effect}")
    print(f"- preserve_condition_effect: {preserve_effect}")
    print(f"- lexical_condition_effect: {lexical_effect}")
    print("\nChoice flips:")
    stress_row = next((item for item in direction_summary if item.get("direction_type") == "stress_pc1" and float(item.get("alpha", -1)) == max(resolve_alpha_values(config, args))), {})
    random_row = next((item for item in direction_summary if item.get("direction_type") == "random" and float(item.get("alpha", -1)) == max(resolve_alpha_values(config, args))), {})
    print(f"- stress_pc1_flip_rate: {stress_row.get('choice_flip_rate')}")
    print(f"- random_flip_rate: {random_row.get('choice_flip_rate')}")
    print("\nNorm:")
    print(f"- mean_relative_norm_change: {mean(row.get('mean_relative_norm_change') for row in norm_rows)}")
    print(f"- max_relative_norm_change: {max((finite_float(row.get('max_relative_norm_change'), -math.inf) for row in norm_rows), default=None)}")
    print("\nStatus:")
    print(status)
    print("\nRecommended next step:")
    if status == "PASS":
        print("If E5 passes, begin cross-model expansion using the validated S3E pipeline.")
    elif status == "PASS_WITH_WARNINGS":
        print("Tune alpha / restrict to robust layers.")
    else:
        print("Do not claim causal functionality; keep E4 as structural evidence only.")


if __name__ == "__main__":
    main()
