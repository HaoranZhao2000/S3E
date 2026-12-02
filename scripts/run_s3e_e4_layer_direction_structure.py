#!/usr/bin/env python3
"""Run E4: layerwise and directional structure analysis for S3E."""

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
    compression_row,
    cosine_distance,
    create_behavior_pair_labels,
    git_commit_hash,
    l2_distance,
    parse_layers,
    validate_subset_behavior_alignment,
    write_json,
)
from run_s3e_e25_latent_signal_audit import centered_cosine_distance  # noqa: E402
from run_s3e_e2b_pairwise_decision_probe import (  # noqa: E402
    ab_logit_row,
    ab_token_ids,
    config_hash,
    model_forward_logits,
    pool_from_array,
    resolve_generative_model,
)
from run_s3e_e3_stress_specificity import (  # noqa: E402
    GROUP_CONDITIONS,
    build_condition_rows,
    enrich_missing_controls,
    first_caption,
    mean,
    per_sample_group_vectors,
)


def progress_enabled(args: argparse.Namespace) -> bool:
    return not getattr(args, "dry_run", False) and sys.stderr.isatty()


def output_paths(output_dir: Path, reports: dict[str, Any] | None = None) -> dict[str, Path]:
    reports = reports or {}
    paths = {
        "behavior_group_labels": output_dir / "behavior_group_labels.csv",
        "decision_state_vectors": output_dir / "decision_state_vectors.npy",
        "decision_state_metadata": output_dir / "decision_state_metadata.jsonl",
        "layerwise_metrics": output_dir / "layerwise_metrics.csv",
        "peak_layer_summary": output_dir / "peak_layer_summary.csv",
        "directional_metrics": output_dir / "directional_metrics.csv",
        "split_half_direction_overlap": output_dir / "split_half_direction_overlap.csv",
        "sourcewise_direction_overlap": output_dir / "sourcewise_direction_overlap.csv",
        "stress_type_direction_overlap": output_dir / "stress_type_direction_overlap.csv",
        "source_layerwise_breakdown": output_dir / "source_layerwise_breakdown.csv",
        "stress_type_layerwise_breakdown": output_dir / "stress_type_layerwise_breakdown.csv",
        "source_directional_breakdown": output_dir / "source_directional_breakdown.csv",
        "stress_type_directional_breakdown": output_dir / "stress_type_directional_breakdown.csv",
        "progress_log": output_dir / "e4_progress.log",
        "extraction_failures": output_dir / "extraction_failures.jsonl",
        "report": output_dir / "e4_layer_direction_structure_report.md",
        "metadata": output_dir / "run_metadata.json",
    }
    if as_bool(reports.get("write_plots", False)):
        paths.update(
            {
                "plot_layerwise_distance_gap": output_dir / "plots" / "layerwise_distance_gap.png",
                "plot_layerwise_pc1_gap": output_dir / "plots" / "layerwise_pc1_gap.png",
                "plot_layerwise_rank_drop": output_dir / "plots" / "layerwise_rank_drop.png",
                "plot_layerwise_condition_pc1": output_dir / "plots" / "layerwise_condition_pc1.png",
                "plot_layerwise_condition_effective_rank": output_dir / "plots" / "layerwise_condition_effective_rank.png",
                "plot_directional_split_half_overlap": output_dir / "plots" / "directional_split_half_overlap.png",
                "plot_stress_vs_control_direction_overlap": output_dir / "plots" / "stress_vs_control_direction_overlap.png",
                "plot_source_layerwise_breakdown": output_dir / "plots" / "source_layerwise_breakdown.png",
                "plot_stress_type_layerwise_breakdown": output_dir / "plots" / "stress_type_layerwise_breakdown.png",
            }
        )
    if as_bool(reports.get("write_latex_tables", False)):
        paths.update(
            {
                "latex_peak_layers": output_dir / "tables" / "peak_layers_latex.tex",
                "latex_directional": output_dir / "tables" / "directional_metrics_latex.tex",
            }
        )
    return paths


def validate_output_cache(metadata_path: Path, expected_hash: str, config: dict[str, Any], overwrite: bool) -> None:
    if overwrite or not metadata_path.exists():
        return
    cache = config.get("cache", {}) or {}
    if not as_bool(cache.get("require_config_hash_match", True)):
        return
    hashes = {str(row.get("config_hash") or "") for row in load_jsonl(metadata_path) if row.get("config_hash")}
    if hashes and hashes != {expected_hash} and as_bool(cache.get("fail_on_cache_config_mismatch", True)):
        raise ValueError(f"E4 cache config hash mismatch: existing={sorted(hashes)} expected={expected_hash}")


def choose_records(records: list[dict[str, Any]], labels: list[dict[str, Any]], config: dict[str, Any], args: argparse.Namespace) -> list[dict[str, Any]]:
    label_map = {row["subset_id"]: row for row in labels}
    enriched = [{**row, **label_map[row["subset_id"]]} for row in records if row.get("subset_id") in label_map]
    if args.debug_max_samples:
        return deterministic_stratified_sample(enriched, int(args.debug_max_samples), int(config.get("seed", 42)), ("source", "stress_type", "behavior_group"))
    return enriched


def resolve_layers(config: dict[str, Any], args: argparse.Namespace) -> list[int] | None:
    if args.layers:
        return parse_layers(args.layers)
    return parse_layers(config.get("probe", {}).get("layers", "all"))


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


def write_progress_line(
    handle: Any,
    *,
    status: str,
    prompt_index: int,
    total_prompts: int,
    vector_index: int,
    failure_count: int,
    start_time: float,
) -> None:
    elapsed = time.monotonic() - start_time
    rate = prompt_index / elapsed if elapsed > 0 and prompt_index else 0.0
    remaining = total_prompts - prompt_index
    eta = remaining / rate if rate > 0 else None
    pct = (100.0 * prompt_index / total_prompts) if total_prompts else 100.0
    handle.write(
        f"{datetime.now(timezone.utc).isoformat()} "
        f"status={status} prompts={prompt_index}/{total_prompts} pct={pct:.2f} "
        f"vectors={vector_index} failures={failure_count} "
        f"rate={rate:.3f}_prompt_per_s elapsed={format_seconds(elapsed)} eta={format_seconds(eta)}\n"
    )
    handle.flush()


def append_phase_progress(path: Path, phase: str, **fields: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    parts = [datetime.now(timezone.utc).isoformat(), f"status={phase}"]
    for key, value in fields.items():
        parts.append(f"{key}={value}")
    with path.open("a", encoding="utf-8") as handle:
        handle.write(" ".join(parts) + "\n")


def extract_vectors(
    prompt_rows: list[dict[str, Any]],
    config: dict[str, Any],
    args: argparse.Namespace,
    cfg_hash: str,
    vector_path: Path,
    progress_path: Path,
) -> tuple[np.ndarray, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    if args.dry_run:
        return np.zeros((0, 0), dtype=np.float32), [], [], []
    model_cfg = dict(config.get("model", {}) or {})
    if args.model_alias:
        model_cfg["model_alias"] = args.model_alias
    model = resolve_generative_model(model_cfg)
    model.load()
    layer_indices = resolve_layers(config, args)
    site = str(config.get("probe", {}).get("representation_site", "pre_answer_token"))
    a_id, b_id, token_warning = ab_token_ids(model)
    vectors: np.memmap | None = None
    vector_index = 0
    metadata: list[dict[str, Any]] = []
    logits: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    progress_every = max(1, int(config.get("progress", {}).get("log_every_prompts", 10)))
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    progress_handle = progress_path.open("w", encoding="utf-8")
    start_time = time.monotonic()
    write_progress_line(
        progress_handle,
        status="started",
        prompt_index=0,
        total_prompts=len(prompt_rows),
        vector_index=0,
        failure_count=0,
        start_time=start_time,
    )
    iterator = tqdm(prompt_rows, desc="E4 all-layer decision states", unit="prompt", disable=not progress_enabled(args))
    try:
        for prompt_index, row in enumerate(iterator, start=1):
            try:
                image = load_image(row["image_path"])
                logit_values, states, logit_error = model_forward_logits(model, image, row["prompt_text"], layer_indices)
                if states is None:
                    raise RuntimeError(logit_error or "missing pre-answer states")
                logit_row = ab_logit_row(row, logit_values, a_id, b_id, raw_output="", parsed={"parsed_choice": None, "parse_status": "logit_only", "parse_reason": "generation_skipped"}, warning="; ".join(part for part in (token_warning, logit_error) if part), cfg_hash=cfg_hash)
                logits.append(logit_row)
                if vectors is None:
                    first_layer = states.get_layer(states.layer_indices[0])
                    first_vector = pool_from_array(first_layer, site)
                    max_rows = len(prompt_rows) * len(states.layer_indices)
                    vector_path.parent.mkdir(parents=True, exist_ok=True)
                    vectors = np.lib.format.open_memmap(
                        vector_path,
                        mode="w+",
                        dtype=np.float32,
                        shape=(max_rows, int(first_vector.shape[-1])),
                    )
                for layer_id in states.layer_indices:
                    vector = pool_from_array(states.get_layer(layer_id), site)
                    vectors[vector_index] = vector
                    metadata.append(
                        {
                            **row,
                            "model_alias": model_cfg.get("model_alias"),
                            "adapter_type": model_cfg.get("adapter_type", "generative_mllm"),
                            "prompt_version": config.get("probe", {}).get("prompt_version"),
                            "representation_site": site,
                            "layer": int(layer_id),
                            "layer_id": int(layer_id),
                            "vector_dim": int(vector.shape[-1]),
                            "vector_index": vector_index,
                            "row_index": vector_index,
                            "config_hash": cfg_hash,
                            "parse_status": "logit_only",
                            "raw_output": "",
                            "parsed_choice": None,
                            "logit_A": logit_row.get("logit_A"),
                            "logit_B": logit_row.get("logit_B"),
                            "A_minus_B_margin": logit_row.get("A_minus_B_margin"),
                        }
                    )
                    vector_index += 1
                if prompt_index % progress_every == 0 or prompt_index == len(prompt_rows):
                    write_progress_line(
                        progress_handle,
                        status="running" if prompt_index < len(prompt_rows) else "extraction_complete",
                        prompt_index=prompt_index,
                        total_prompts=len(prompt_rows),
                        vector_index=vector_index,
                        failure_count=len(failures),
                        start_time=start_time,
                    )
                if prompt_index % 25 == 0:
                    gc.collect()
                    try:
                        import torch

                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception:
                        pass
            except Exception as exc:
                failures.append({"subset_id": row.get("subset_id"), "condition_name": row.get("condition_name"), "error": str(exc)})
                write_progress_line(
                    progress_handle,
                    status="prompt_failed",
                    prompt_index=prompt_index,
                    total_prompts=len(prompt_rows),
                    vector_index=vector_index,
                    failure_count=len(failures),
                    start_time=start_time,
                )
    finally:
        write_progress_line(
            progress_handle,
            status="closed",
            prompt_index=min(len(prompt_rows), len(logits) + len(failures)),
            total_prompts=len(prompt_rows),
            vector_index=vector_index,
            failure_count=len(failures),
            start_time=start_time,
        )
        progress_handle.close()
    matrix = vectors[:vector_index] if vectors is not None else np.zeros((0, 0), dtype=np.float32)
    return matrix, metadata, logits, failures


def vector_groups(vectors: np.ndarray, metadata: list[dict[str, Any]], subset_ids: set[str], condition_group: str, layer_id: int) -> np.ndarray | None:
    conditions = set(GROUP_CONDITIONS[condition_group])
    indices = [
        int(row["vector_index"])
        for row in metadata
        if row.get("subset_id") in subset_ids and row.get("condition_name") in conditions and int(row["layer_id"]) == layer_id
    ]
    if not indices:
        return None
    return np.asarray(vectors[indices], dtype=np.float32)


def per_sample_balanced(vectors: np.ndarray, metadata: list[dict[str, Any]], subset_ids: set[str], condition_group: str, layer_id: int) -> dict[str, np.ndarray]:
    conditions = set(GROUP_CONDITIONS[condition_group])
    by_id: dict[str, list[np.ndarray]] = defaultdict(list)
    for row in metadata:
        sid = str(row.get("subset_id"))
        if sid in subset_ids and row.get("condition_name") in conditions and int(row["layer_id"]) == layer_id:
            by_id[sid].append(np.asarray(vectors[int(row["vector_index"])], dtype=np.float32))
    return {sid: np.mean(np.vstack(items), axis=0).astype(np.float32) for sid, items in by_id.items() if items}


def layerwise_metrics(vectors: np.ndarray, metadata: list[dict[str, Any]], records: list[dict[str, Any]], scope: str, group_field: str | None = None) -> list[dict[str, Any]]:
    grouped_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        grouped_records[str(row.get(group_field) or "overall") if group_field else "overall"].append(row)
    layers = sorted({int(row["layer_id"]) for row in metadata})
    rows: list[dict[str, Any]] = []
    for group, subset in sorted(grouped_records.items()):
        subset_ids = {str(row["subset_id"]) for row in subset}
        for layer_id in layers:
            matrices = {name: vector_groups(vectors, metadata, subset_ids, name, layer_id) for name in ("structured_stress", "preserve", "lexical", "random_negative")}
            if matrices["structured_stress"] is None or matrices["preserve"] is None:
                continue
            comps = {name: compression_row(matrix) for name, matrix in matrices.items() if matrix is not None and len(matrix) >= 2}
            stress_by_id = per_sample_balanced(vectors, metadata, subset_ids, "structured_stress", layer_id)
            row = {
                "scope": scope,
                "group": group,
                "source": group if group_field == "source" else "",
                "stress_type": group if group_field == "stress_type" else "",
                "behavior_group": group if group_field == "behavior_group" else "",
                "layer_id": layer_id,
                "n_samples": len(subset_ids),
            }
            for condition, matrix in matrices.items():
                if matrix is None:
                    continue
                norms = np.linalg.norm(matrix, axis=1)
                comp = comps.get(condition, {})
                row.update(
                    {
                        f"{condition}_mean_activation_norm": float(np.mean(norms)),
                        f"{condition}_std_activation_norm": float(np.std(norms)),
                        f"{condition}_pc1": comp.get("pc1_variance_ratio"),
                        f"{condition}_participation_ratio": comp.get("participation_ratio"),
                        f"{condition}_effective_rank": comp.get("effective_rank"),
                        f"{condition}_k90": comp.get("k90"),
                    }
                )
            for control in ("preserve", "lexical", "random_negative"):
                if control not in comps:
                    continue
                control_by_id = per_sample_balanced(vectors, metadata, subset_ids, control, layer_id)
                common = sorted(set(stress_by_id) & set(control_by_id))
                row.update(
                    {
                        f"stress_vs_{control}_distance_gap": mean(cosine_distance(stress_by_id[sid], control_by_id[sid]) for sid in common),
                        f"stress_vs_{control}_centered_cosine_gap": mean(centered_cosine_distance(stress_by_id[sid], control_by_id[sid]) for sid in common),
                        f"stress_vs_{control}_l2_gap": mean(l2_distance(stress_by_id[sid], control_by_id[sid]) for sid in common),
                        f"stress_vs_{control}_delta_norm_gap": mean(np.linalg.norm(stress_by_id[sid]) - np.linalg.norm(control_by_id[sid]) for sid in common),
                        f"stress_vs_{control}_pc1_gap": comps["structured_stress"]["pc1_variance_ratio"] - comps[control]["pc1_variance_ratio"],
                        f"stress_vs_{control}_pr_drop": comps[control]["participation_ratio"] - comps["structured_stress"]["participation_ratio"],
                        f"stress_vs_{control}_effective_rank_drop": comps[control]["effective_rank"] - comps["structured_stress"]["effective_rank"],
                        f"stress_vs_{control}_k90_drop": comps[control]["k90"] - comps["structured_stress"]["k90"],
                    }
                )
            rows.append(row)
    return rows


def to_float(value: Any, default: float = -math.inf) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    return numeric if math.isfinite(numeric) else default


def peak_layer_summary(rows: list[dict[str, Any]], primary_group: str = "strict_correct") -> list[dict[str, Any]]:
    primary = [row for row in rows if row.get("scope") == "behavior_group" and row.get("behavior_group") == primary_group]
    if not primary:
        primary = [row for row in rows if row.get("scope") == "overall"]
    metrics = {
        "peak_distance_layer": "stress_vs_preserve_distance_gap",
        "peak_pc1_gap_layer": "stress_vs_preserve_pc1_gap",
        "peak_rank_drop_layer": "stress_vs_preserve_effective_rank_drop",
    }
    summary: dict[str, Any] = {"primary_group": primary_group}
    for label, metric in metrics.items():
        best = max(primary, key=lambda row: to_float(row.get(metric)), default={})
        summary[label] = best.get("layer_id")
        summary[label.replace("_layer", "_value")] = best.get(metric)
    normalized_rows = []
    for row in primary:
        combined = sum(max(to_float(row.get(metric), 0.0), 0.0) for metric in metrics.values())
        normalized_rows.append((combined, row))
    best_combined = max(normalized_rows, key=lambda item: item[0], default=(None, {}))[1]
    summary["peak_combined_layer"] = best_combined.get("layer_id")
    summary["peak_combined_score"] = next((score for score, row in normalized_rows if row is best_combined), None)
    return [summary]


def _configured_primary_layers(config: dict[str, Any]) -> list[int]:
    layers = []
    for layer in config.get("directional_metrics", {}).get("primary_layers", []):
        if isinstance(layer, str) and layer.lower() in {"auto", "auto_peak", "auto_peak_layer", "peak"}:
            continue
        layers.append(int(layer))
    return layers


def primary_layer(config: dict[str, Any], args: argparse.Namespace, peak: dict[str, Any] | None = None) -> int:
    if args.primary_layer is not None:
        return int(args.primary_layer)
    layers = _configured_primary_layers(config)
    if layers:
        return int(layers[0])
    peak = peak or {}
    for key in ("peak_combined_layer", "peak_distance_layer", "peak_pc1_gap_layer", "peak_rank_drop_layer"):
        if peak.get(key) is not None:
            return int(peak[key])
    return 35


def breakdown_extrema(
    rows: list[dict[str, Any]],
    metric: str,
    layer_id: int,
) -> tuple[dict[str, Any], dict[str, Any], int | None]:
    candidates = [
        row
        for row in rows
        if int(row.get("layer_id", -1)) == layer_id and math.isfinite(to_float(row.get(metric), math.nan))
    ]
    used_layer: int | None = layer_id
    if not candidates:
        candidates = [row for row in rows if math.isfinite(to_float(row.get(metric), math.nan))]
        used_layer = None
    strongest = max(candidates, key=lambda row: to_float(row.get(metric)), default={})
    weakest = min(candidates, key=lambda row: to_float(row.get(metric), math.inf), default={})
    return strongest, weakest, used_layer


BREAKDOWN_METRICS = {
    "distance_gap": "stress_vs_preserve_distance_gap",
    "pc1_gap": "stress_vs_preserve_pc1_gap",
    "rank_drop": "stress_vs_preserve_effective_rank_drop",
}


def format_breakdown_extreme(row: dict[str, Any], metric: str, layer_id: int | None) -> str:
    group = row.get("group") if row else None
    value = row.get(metric) if row else None
    layer_text = "all_layers" if layer_id is None else f"layer{layer_id}"
    return f"{group}, {layer_text}, value={value}"


def append_extrema_lines(
    lines: list[str],
    *,
    prefix: str,
    rows: list[dict[str, Any]],
    metric_label: str,
    metric: str,
    layer_id: int,
) -> None:
    strongest, weakest, used_layer = breakdown_extrema(rows, metric, layer_id)
    lines.append(f"- strongest {prefix} by {metric_label} @ layer{layer_id}: {format_breakdown_extreme(strongest, metric, used_layer)}")
    lines.append(f"- weakest {prefix} by {metric_label} @ layer{layer_id}: {format_breakdown_extreme(weakest, metric, used_layer)}")


def breakdown_summary_lines(
    source_rows: list[dict[str, Any]],
    stress_rows: list[dict[str, Any]],
    peak: dict[str, Any],
    primary_layer_id: int,
) -> list[str]:
    lines = [
        "Primary-layer breakdown:",
        f"- primary_layer: {primary_layer_id}",
    ]
    append_extrema_lines(
        lines,
        prefix="source",
        rows=source_rows,
        metric_label="distance_gap",
        metric=BREAKDOWN_METRICS["distance_gap"],
        layer_id=primary_layer_id,
    )
    for label, metric in BREAKDOWN_METRICS.items():
        append_extrema_lines(
            lines,
            prefix="stress_type",
            rows=stress_rows,
            metric_label=label,
            metric=metric,
            layer_id=primary_layer_id,
        )

    lines.extend(["", "Peak-layer breakdown:"])
    peak_specs = [
        ("peak_distance_layer", "distance_gap"),
        ("peak_pc1_gap_layer", "pc1_gap"),
        ("peak_rank_drop_layer", "rank_drop"),
    ]
    for peak_key, metric_label in peak_specs:
        layer_value = peak.get(peak_key)
        if layer_value is None:
            lines.append(f"- {peak_key}: None")
            continue
        layer_id = int(layer_value)
        metric = BREAKDOWN_METRICS[metric_label]
        strongest, weakest, used_layer = breakdown_extrema(stress_rows, metric, layer_id)
        lines.append(f"- {peak_key}: {layer_id}")
        lines.append(f"  strongest stress_type by {metric_label}: {format_breakdown_extreme(strongest, metric, used_layer)}")
        lines.append(f"  weakest stress_type by {metric_label}: {format_breakdown_extreme(weakest, metric, used_layer)}")
    return lines


def pc1_direction(matrix: np.ndarray) -> np.ndarray | None:
    if matrix is None or len(matrix) < 2:
        return None
    centered = matrix.astype(np.float32) - matrix.astype(np.float32).mean(axis=0, keepdims=True)
    if not np.any(centered):
        return None
    try:
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    vec = vh[0].astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else None


def abs_cosine(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    if a is None or b is None:
        return None
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 0:
        return None
    return abs(float(np.dot(a, b) / denom))


def selected_direction_layers(layer_rows: list[dict[str, Any]], config: dict[str, Any], args: argparse.Namespace) -> list[int]:
    directional = config.get("directional_metrics", {}) or {}
    layers = set(_configured_primary_layers(config))
    if args.primary_layer is not None:
        layers.add(int(args.primary_layer))
    strict = [row for row in layer_rows if row.get("scope") == "behavior_group" and row.get("behavior_group") == config.get("analysis", {}).get("primary_behavior_group", "strict_correct")]
    top_pc1 = sorted(strict, key=lambda row: to_float(row.get("stress_vs_preserve_pc1_gap")), reverse=True)[: int(directional.get("include_top_k_layers_by_pc1_gap", 5))]
    top_rank = sorted(strict, key=lambda row: to_float(row.get("stress_vs_preserve_effective_rank_drop")), reverse=True)[: int(directional.get("include_top_k_layers_by_rank_drop", 5))]
    layers.update(int(row["layer_id"]) for row in top_pc1 + top_rank if row.get("layer_id") is not None)
    return sorted(layers)


def split_half_overlap(vectors: np.ndarray, metadata: list[dict[str, Any]], records: list[dict[str, Any]], layer_id: int, seed: int) -> dict[str, Any]:
    ids = [str(row["subset_id"]) for row in records]
    rng = np.random.default_rng(seed + layer_id)
    rng.shuffle(ids)
    half = len(ids) // 2
    a_ids = set(ids[:half])
    b_ids = set(ids[half:])
    row: dict[str, Any] = {"layer_id": layer_id}
    for condition in ("structured_stress", "preserve", "lexical", "random_negative"):
        da = pc1_direction(vector_groups(vectors, metadata, a_ids, condition, layer_id))
        db = pc1_direction(vector_groups(vectors, metadata, b_ids, condition, layer_id))
        key = "stress" if condition == "structured_stress" else condition
        row[f"{key}_split_half_overlap"] = abs_cosine(da, db)
    return row


def direction_metrics(vectors: np.ndarray, metadata: list[dict[str, Any]], records: list[dict[str, Any]], selected_layers: list[int], config: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = np.random.default_rng(int(config.get("seed", 42)))
    subset_ids = {str(row["subset_id"]) for row in records}
    n_random = int(config.get("directional_metrics", {}).get("n_random_directions", 20))
    rows = []
    split_rows = []
    for layer_id in selected_layers:
        directions = {condition: pc1_direction(vector_groups(vectors, metadata, subset_ids, condition, layer_id)) for condition in ("structured_stress", "preserve", "lexical", "random_negative")}
        stress = directions["structured_stress"]
        random_overlaps = []
        if stress is not None:
            for _ in range(n_random):
                random_vec = rng.normal(size=stress.shape).astype(np.float32)
                random_vec /= max(float(np.linalg.norm(random_vec)), 1e-12)
                random_overlaps.append(abs_cosine(stress, random_vec) or 0.0)
        split = split_half_overlap(vectors, metadata, records, layer_id, int(config.get("seed", 42)))
        split_rows.append(split)
        rows.append(
            {
                "layer_id": layer_id,
                "stress_preserve_direction_overlap": abs_cosine(stress, directions["preserve"]),
                "stress_lexical_direction_overlap": abs_cosine(stress, directions["lexical"]),
                "stress_random_direction_overlap": abs_cosine(stress, directions["random_negative"]),
                "preserve_lexical_direction_overlap": abs_cosine(directions["preserve"], directions["lexical"]),
                "random_overlap_mean": float(np.mean(random_overlaps)) if random_overlaps else None,
                "random_overlap_std": float(np.std(random_overlaps)) if random_overlaps else None,
                "stress_split_half_minus_random_baseline": None if split.get("stress_split_half_overlap") is None or not random_overlaps else split["stress_split_half_overlap"] - float(np.mean(random_overlaps)),
                **split,
            }
        )
    return rows, split_rows


def slice_direction_overlap(vectors: np.ndarray, metadata: list[dict[str, Any]], records: list[dict[str, Any]], selected_layers: list[int], group_field: str, config: dict[str, Any]) -> list[dict[str, Any]]:
    min_size = int(config.get("directional_metrics", {}).get("min_slice_size", 50))
    all_ids = {str(row["subset_id"]) for row in records}
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        groups[str(row.get(group_field) or "")].append(row)
    rows = []
    for layer_id in selected_layers:
        global_stress = pc1_direction(vector_groups(vectors, metadata, all_ids, "structured_stress", layer_id))
        global_preserve = pc1_direction(vector_groups(vectors, metadata, all_ids, "preserve", layer_id))
        global_lexical = pc1_direction(vector_groups(vectors, metadata, all_ids, "lexical", layer_id))
        for group, subset in sorted(groups.items()):
            if len(subset) < min_size:
                continue
            ids = {str(row["subset_id"]) for row in subset}
            stress = pc1_direction(vector_groups(vectors, metadata, ids, "structured_stress", layer_id))
            rows.append(
                {
                    "scope": group_field,
                    "group": group,
                    "layer_id": layer_id,
                    "n_samples": len(subset),
                    "stress_global_overlap": abs_cosine(stress, global_stress),
                    "stress_preserve_global_overlap": abs_cosine(stress, global_preserve),
                    "stress_lexical_global_overlap": abs_cosine(stress, global_lexical),
                }
            )
    return rows


def determine_status(peaks: list[dict[str, Any]], directional_rows: list[dict[str, Any]]) -> str:
    peak = peaks[0] if peaks else {}
    pc1 = to_float(peak.get("peak_pc1_gap_value"), 0.0)
    rank = to_float(peak.get("peak_rank_drop_value"), 0.0)
    stress_split = mean(row.get("stress_split_half_overlap") for row in directional_rows)
    random_base = mean(row.get("random_overlap_mean") for row in directional_rows)
    if pc1 > 0 and rank > 0 and stress_split is not None and random_base is not None and stress_split > random_base:
        return "PASS"
    if pc1 > 0 or rank > 0:
        return "PASS_WITH_WARNINGS"
    return "FAIL"


def write_report(
    path: Path,
    config: dict[str, Any],
    counts: Counter[str],
    peaks: list[dict[str, Any]],
    directional: list[dict[str, Any]],
    status: str,
    breakdown_lines: list[str] | None = None,
) -> None:
    peak = peaks[0] if peaks else {}
    primary_layer = primary_layer_from_peak(config, peak)
    layer35 = next((row for row in directional if int(row.get("layer_id", -1)) == primary_layer), {})
    lines = [
        "# E4 Layerwise / Directional Structure Report",
        "",
        "## Overview",
        "",
        f"- model: `{config.get('model', {}).get('model_alias')}`",
        f"- subset: `{config.get('subset_path')}`",
        f"- E1 behavior path: `{config.get('e1_behavior_path')}`",
        f"- E3 path: `{config.get('e3_output_dir')}`",
        f"- probe: `{config.get('probe', {}).get('prompt_version')}`",
        f"- representation_site: `{config.get('probe', {}).get('representation_site')}`",
        "",
        "## Behavior Groups",
        "",
        f"- strict_correct: `{counts.get('strict_correct', 0)}`",
        f"- one_side_correct: `{counts.get('one_side_correct', 0)}`",
        f"- both_wrong: `{counts.get('both_wrong', 0)}`",
        "",
        "## Layerwise Structure",
        "",
        f"- peak distance layer: `{peak.get('peak_distance_layer')}`",
        f"- peak PC1 gap layer: `{peak.get('peak_pc1_gap_layer')}`",
        f"- peak rank drop layer: `{peak.get('peak_rank_drop_layer')}`",
        f"- peak combined layer: `{peak.get('peak_combined_layer')}`",
        "",
        "## Breakdown Summary",
        "",
        *(breakdown_lines or ["NOT_AVAILABLE"]),
        "",
        "## Directional Structure",
        "",
        f"- layer {primary_layer} stress split-half overlap: `{layer35.get('stress_split_half_overlap')}`",
        f"- layer {primary_layer} preserve split-half overlap: `{layer35.get('preserve_split_half_overlap')}`",
        f"- layer {primary_layer} lexical split-half overlap: `{layer35.get('lexical_split_half_overlap')}`",
        f"- layer {primary_layer} stress-preserve direction overlap: `{layer35.get('stress_preserve_direction_overlap')}`",
        f"- layer {primary_layer} stress-lexical direction overlap: `{layer35.get('stress_lexical_direction_overlap')}`",
        f"- random direction baseline: `{layer35.get('random_overlap_mean')}`",
        "",
        "## Decision",
        "",
        f"`{status}`",
        "",
        "## Recommended Next Step",
        "",
    ]
    if status == "PASS":
        lines.append("Run E5 Layer/Direction Intervention.")
    elif status == "PASS_WITH_WARNINGS":
        lines.append("Run E5 only on robust layers / slices.")
    else:
        lines.append("Do not run intervention yet; revisit representation site or model choice.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def primary_layer_from_peak(config: dict[str, Any], peak: dict[str, Any]) -> int:
    args = argparse.Namespace(primary_layer=None)
    return primary_layer(config, args, peak)


def write_plots(paths: dict[str, Path], layer_rows: list[dict[str, Any]], directional_rows: list[dict[str, Any]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    strict = [row for row in layer_rows if row.get("scope") == "behavior_group" and row.get("behavior_group") == "strict_correct"]
    if "plot_layerwise_distance_gap" in paths and strict:
        paths["plot_layerwise_distance_gap"].parent.mkdir(parents=True, exist_ok=True)
        for key, out_path, ylabel in [
            ("stress_vs_preserve_distance_gap", paths["plot_layerwise_distance_gap"], "distance"),
            ("stress_vs_preserve_pc1_gap", paths["plot_layerwise_pc1_gap"], "PC1 gap"),
            ("stress_vs_preserve_effective_rank_drop", paths["plot_layerwise_rank_drop"], "rank drop"),
        ]:
            plt.figure(figsize=(7, 4))
            plt.plot([row["layer_id"] for row in strict], [row.get(key) for row in strict])
            plt.xlabel("layer")
            plt.ylabel(ylabel)
            plt.tight_layout()
            plt.savefig(out_path, dpi=160)
            plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--debug-max-samples", type=int)
    parser.add_argument("--layers", default=None)
    parser.add_argument("--primary-layer", type=int)
    parser.add_argument("--model-alias")
    parser.add_argument("--skip-directional", action="store_true")
    parser.add_argument("--skip-random-negative", action="store_true")
    parser.add_argument("--resume-extraction", action="store_true", help="Reuse existing E4 decision_state_vectors.npy and decision_state_metadata.jsonl, then rerun metrics/reports.")
    parser.add_argument("--skip-extraction", action="store_true", help="Alias for --resume-extraction.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config)
    config = read_config(config_path)
    if args.model_alias:
        config.setdefault("model", {})["model_alias"] = args.model_alias
    if args.skip_directional:
        config.setdefault("directional_metrics", {})["enabled"] = False
    if args.skip_random_negative:
        config["conditions"]["random_negative_original"]["enabled"] = False
        config["conditions"]["random_negative_swapped"]["enabled"] = False
    output_dir = Path(config["output_dir"])
    paths = output_paths(output_dir, config.get("reports", {}))
    overwrite = args.overwrite or as_bool(config.get("overwrite", False))
    ensure_writable(paths, overwrite, args.dry_run)
    cfg_hash = config_hash(config)
    validate_output_cache(paths["decision_state_metadata"], cfg_hash, config, overwrite)

    subset = attach_resolved_image_paths(load_jsonl(Path(config["subset_path"])), config)
    behavior = load_jsonl(Path(config["e1_behavior_path"]))
    validate_subset_behavior_alignment(subset, behavior, args.debug_max_samples is None)
    labels = create_behavior_pair_labels(behavior)
    records = choose_records(subset, labels, config, args)
    records, generated_controls = enrich_missing_controls(records, config)
    prompt_rows = build_condition_rows(records, config)
    resume_extraction = bool(args.resume_extraction or args.skip_extraction)
    if resume_extraction:
        if not paths["decision_state_vectors"].exists() or not paths["decision_state_metadata"].exists():
            raise FileNotFoundError(
                "Cannot resume E4 extraction; expected existing "
                f"{paths['decision_state_vectors']} and {paths['decision_state_metadata']}"
            )
        vectors = np.load(paths["decision_state_vectors"], mmap_mode="r")
        metadata = load_jsonl(paths["decision_state_metadata"])
        logits = []
        failures = load_jsonl(paths["extraction_failures"]) if paths["extraction_failures"].exists() else []
        append_phase_progress(
            paths["progress_log"],
            "resumed_extraction_artifacts",
            vectors=int(vectors.shape[0]),
            metadata_rows=len(metadata),
            failures=len(failures),
        )
    else:
        vectors, metadata, logits, failures = extract_vectors(
            prompt_rows,
            config,
            args,
            cfg_hash,
            paths["decision_state_vectors"],
            paths["progress_log"],
        )
        append_phase_progress(
            paths["progress_log"],
            "extraction_artifacts_ready",
            vectors=int(vectors.shape[0]),
            metadata_rows=len(metadata),
            logits=len(logits),
            failures=len(failures),
        )
        if not args.dry_run:
            write_jsonl(paths["decision_state_metadata"], metadata)
            write_jsonl(paths["extraction_failures"], failures)
            append_phase_progress(paths["progress_log"], "extraction_artifacts_written")
    label_rows = [{key: row.get(key) for key in ("subset_id", "original_correct", "swapped_correct", "strict_swap_robust_correct", "one_side_correct", "both_wrong", "avg_pair_correct", "behavior_group")} for row in labels if row.get("subset_id") in {record["subset_id"] for record in records}]

    layer_rows = []
    if len(metadata):
        append_phase_progress(paths["progress_log"], "layerwise_metrics_started")
        layer_rows.extend(layerwise_metrics(vectors, metadata, records, "overall"))
        append_phase_progress(paths["progress_log"], "layerwise_overall_done", rows=len(layer_rows))
        layer_rows.extend(layerwise_metrics(vectors, metadata, records, "behavior_group", "behavior_group"))
        append_phase_progress(paths["progress_log"], "layerwise_behavior_groups_done", rows=len(layer_rows))
    strict_records = [row for row in records if row.get("behavior_group") == config.get("analysis", {}).get("primary_behavior_group", "strict_correct")]
    if len(metadata):
        append_phase_progress(paths["progress_log"], "breakdowns_started")
    source_rows = layerwise_metrics(vectors, metadata, strict_records, "source", "source") if len(metadata) else []
    stress_rows = layerwise_metrics(vectors, metadata, strict_records, "stress_type", "stress_type") if len(metadata) else []
    if len(metadata):
        append_phase_progress(paths["progress_log"], "breakdowns_done", source_rows=len(source_rows), stress_type_rows=len(stress_rows))
    peaks = peak_layer_summary(layer_rows, config.get("analysis", {}).get("primary_behavior_group", "strict_correct"))
    selected_layers = selected_direction_layers(layer_rows, config, args) if len(metadata) else []
    append_phase_progress(paths["progress_log"], "peak_layers_done", selected_direction_layers=",".join(str(layer) for layer in selected_layers))
    directional_rows: list[dict[str, Any]] = []
    split_rows: list[dict[str, Any]] = []
    source_dir: list[dict[str, Any]] = []
    stress_dir: list[dict[str, Any]] = []
    if as_bool(config.get("directional_metrics", {}).get("enabled", True)) and not args.skip_directional and len(metadata):
        append_phase_progress(paths["progress_log"], "directional_metrics_started", selected_layers=",".join(str(layer) for layer in selected_layers))
        directional_rows, split_rows = direction_metrics(vectors, metadata, strict_records, selected_layers, config)
        append_phase_progress(paths["progress_log"], "directional_global_done", directional_rows=len(directional_rows), split_rows=len(split_rows))
        source_dir = slice_direction_overlap(vectors, metadata, strict_records, selected_layers, "source", config)
        stress_dir = slice_direction_overlap(vectors, metadata, strict_records, selected_layers, "stress_type", config)
        append_phase_progress(paths["progress_log"], "directional_breakdowns_done", source_rows=len(source_dir), stress_type_rows=len(stress_dir))
    status = determine_status(peaks, directional_rows)
    counts = Counter(row.get("behavior_group") for row in records)
    peak = peaks[0] if peaks else {}
    summary_layer = primary_layer(config, args, peak)
    breakdown_lines = breakdown_summary_lines(source_rows, stress_rows, peak, summary_layer)

    if not args.dry_run:
        append_phase_progress(paths["progress_log"], "writing_outputs_started", status=status)
        paths["decision_state_vectors"].parent.mkdir(parents=True, exist_ok=True)
        if not paths["decision_state_vectors"].exists():
            np.save(paths["decision_state_vectors"], vectors)
        write_csv(paths["behavior_group_labels"], label_rows)
        write_jsonl(paths["decision_state_metadata"], metadata)
        write_jsonl(paths["extraction_failures"], failures)
        write_csv(paths["layerwise_metrics"], layer_rows)
        write_csv(paths["peak_layer_summary"], peaks)
        write_csv(paths["directional_metrics"], directional_rows)
        write_csv(paths["split_half_direction_overlap"], split_rows)
        write_csv(paths["sourcewise_direction_overlap"], source_dir)
        write_csv(paths["stress_type_direction_overlap"], stress_dir)
        write_csv(paths["source_layerwise_breakdown"], source_rows)
        write_csv(paths["stress_type_layerwise_breakdown"], stress_rows)
        write_csv(paths["source_directional_breakdown"], source_dir)
        write_csv(paths["stress_type_directional_breakdown"], stress_dir)
        write_report(paths["report"], config, counts, peaks, directional_rows, status, breakdown_lines)
        write_plots(paths, layer_rows, directional_rows)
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
                "model_alias": config.get("model", {}).get("model_alias"),
                "adapter_type": config.get("model", {}).get("adapter_type"),
                "seed": config.get("seed"),
                "prompt_version": config.get("probe", {}).get("prompt_version"),
                "representation_site": config.get("probe", {}).get("representation_site"),
                "layers": resolve_layers(config, args),
                "enabled_conditions": [name for name, cfg in config.get("conditions", {}).items() if as_bool(cfg.get("enabled", True))],
                "generated_control_count": len(generated_controls),
                "output_paths": {key: str(value) for key, value in paths.items()},
                "n_records": len(records),
                "n_prompts": len(prompt_rows),
                "n_vectors": int(vectors.shape[0]),
                "selected_direction_layers": selected_layers,
                "failures": failures,
                "status": status,
            },
        )
        append_phase_progress(paths["progress_log"], "completed", status_value=status)

    summary_layer_row = next(
        (
            row
            for row in layer_rows
            if row.get("scope") == "behavior_group"
            and row.get("behavior_group") == "strict_correct"
            and int(row.get("layer_id", -1)) == summary_layer
        ),
        {},
    )
    summary_direction_row = next(
        (row for row in directional_rows if int(row.get("layer_id", -1)) == summary_layer),
        {},
    )
    print("E4 Layerwise / Directional Structure completed.")
    print("\nModel:")
    print(config.get("model", {}).get("model_alias"))
    print("\nSamples:")
    print(f"- total subset_ids: {len(records)}")
    print(f"- strict_correct: {counts.get('strict_correct', 0)}")
    print(f"- one_side_correct: {counts.get('one_side_correct', 0)}")
    print(f"- both_wrong: {counts.get('both_wrong', 0)}")
    print("\nLayerwise:")
    print(f"- peak_distance_layer: {peak.get('peak_distance_layer')}")
    print(f"- peak_pc1_gap_layer: {peak.get('peak_pc1_gap_layer')}")
    print(f"- peak_rank_drop_layer: {peak.get('peak_rank_drop_layer')}")
    print(f"- summary_layer: {summary_layer}")
    print(f"- summary_layer_distance_gap: {summary_layer_row.get('stress_vs_preserve_distance_gap')}")
    print(f"- summary_layer_pc1_gap: {summary_layer_row.get('stress_vs_preserve_pc1_gap')}")
    print(f"- summary_layer_rank_drop: {summary_layer_row.get('stress_vs_preserve_effective_rank_drop')}")
    print("\nDirectional:")
    print(f"- selected_layers: {selected_layers}")
    print(f"- summary_layer: {summary_layer}")
    print(f"- stress_split_half_overlap: {summary_direction_row.get('stress_split_half_overlap')}")
    print(f"- preserve_split_half_overlap: {summary_direction_row.get('preserve_split_half_overlap')}")
    print(f"- lexical_split_half_overlap: {summary_direction_row.get('lexical_split_half_overlap')}")
    print(f"- stress_preserve_direction_overlap: {summary_direction_row.get('stress_preserve_direction_overlap')}")
    print(f"- stress_lexical_direction_overlap: {summary_direction_row.get('stress_lexical_direction_overlap')}")
    print(f"- random_direction_baseline: {summary_direction_row.get('random_overlap_mean')}")
    print("\nBreakdown:")
    for line in breakdown_lines:
        print(line)
    print("\nStatus:")
    print(status)
    print("\nRecommended next step:")
    if status == "PASS":
        print("If E4 passes, run E5 Layer/Direction Intervention.")
    elif status == "PASS_WITH_WARNINGS":
        print("Run E5 only on robust layers / slices.")
    else:
        print("Do not run intervention yet; revisit representation site or model choice.")


if __name__ == "__main__":
    main()
