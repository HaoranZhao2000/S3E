#!/usr/bin/env python3
"""Run E3: stress specificity / selectivity control for S3E."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import random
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
    prompt_hash,
    validate_subset_behavior_alignment,
    write_json,
)
from run_s3e_e25_latent_signal_audit import centered_cosine_distance  # noqa: E402
from run_s3e_e2b_pairwise_decision_probe import (  # noqa: E402
    ab_logit_row,
    ab_token_ids,
    config_hash,
    generate_output_and_states,
    model_forward_logits,
    pool_from_array,
    resolve_generative_model,
)


CAPTION_ALIASES = {
    "positive": ["positive_caption", "caption", "correct_caption"],
    "stress": ["stress_caption", "hard_negative_caption", "negative_caption"],
    "preserve": ["preserve_caption", "paraphrase_caption", "positive_preserve_caption"],
    "lexical_control": ["lexical_control_caption", "lexical_caption", "surface_control_caption", "word_control_caption"],
    "random_negative": ["random_negative_caption", "random_caption", "random_neg_caption"],
}
E2B_CONDITION_MAP = {
    "stress_original": "structured_stress_original",
    "stress_swapped": "structured_stress_swapped",
    "preserve_pair": "preserve_original",
}
GROUP_CONDITIONS = {
    "structured_stress": ["structured_stress_original", "structured_stress_swapped"],
    "preserve": ["preserve_original", "preserve_swapped"],
    "lexical": ["lexical_original", "lexical_swapped"],
    "random_negative": ["random_negative_original", "random_negative_swapped"],
}


def progress_enabled(args: argparse.Namespace) -> bool:
    return not getattr(args, "dry_run", False) and sys.stderr.isatty()


def output_paths(output_dir: Path, reports: dict[str, Any] | None = None) -> dict[str, Path]:
    reports = reports or {}
    paths = {
        "behavior_group_labels": output_dir / "behavior_group_labels.csv",
        "control_condition_availability": output_dir / "control_condition_availability.csv",
        "generated_control_captions": output_dir / "generated_control_captions.csv",
        "decision_state_vectors": output_dir / "decision_state_vectors.npy",
        "decision_state_metadata": output_dir / "decision_state_metadata.jsonl",
        "selectivity_metrics_by_condition": output_dir / "selectivity_metrics_by_condition.csv",
        "correct_only_selectivity": output_dir / "correct_only_selectivity.csv",
        "behavior_group_selectivity": output_dir / "behavior_group_selectivity.csv",
        "source_breakdown": output_dir / "source_breakdown.csv",
        "stress_type_breakdown": output_dir / "stress_type_breakdown.csv",
        "position_control_summary": output_dir / "position_control_summary.csv",
        "extraction_failures": output_dir / "extraction_failures.jsonl",
        "progress_log": output_dir / "e3_progress.log",
        "report": output_dir / "e3_stress_specificity_report.md",
        "metadata": output_dir / "run_metadata.json",
    }
    if as_bool(reports.get("write_plots", False)):
        paths.update(
            {
                "plot_selectivity_correct_only": output_dir / "plots" / "selectivity_correct_only.png",
                "plot_pc1_by_condition": output_dir / "plots" / "pc1_by_condition.png",
                "plot_rank_by_condition": output_dir / "plots" / "rank_by_condition.png",
                "plot_source_breakdown": output_dir / "plots" / "source_breakdown.png",
                "plot_stress_type_breakdown": output_dir / "plots" / "stress_type_breakdown.png",
                "plot_position_control": output_dir / "plots" / "position_control.png",
            }
        )
    if as_bool(reports.get("write_latex_tables", False)):
        paths.update(
            {
                "latex_correct_only": output_dir / "tables" / "correct_only_selectivity_latex.tex",
                "latex_stress_type": output_dir / "tables" / "stress_type_selectivity_latex.tex",
            }
        )
    return paths


def append_progress(path: Path, phase: str, **fields: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    parts = [datetime.now(timezone.utc).isoformat(), f"status={phase}"]
    parts.extend(f"{key}={value}" for key, value in fields.items())
    with path.open("a", encoding="utf-8") as handle:
        handle.write(" ".join(parts) + "\n")


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected object at {path}:{line_number}")
            yield row


def mean(values: Iterable[Any]) -> float | None:
    clean = []
    for value in values:
        if value in (None, ""):
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(numeric):
            clean.append(numeric)
    return float(np.mean(clean)) if clean else None


def first_caption(row: dict[str, Any], caption_type: str) -> tuple[str, str | None]:
    for field in CAPTION_ALIASES.get(caption_type, [f"{caption_type}_caption"]):
        value = str(row.get(field) or "").strip()
        if value:
            return value, field
    return "", None


def lexical_surface_control(caption: str) -> str:
    text = " ".join(str(caption or "").strip().split())
    if not text:
        return text
    if text.endswith("."):
        return text[:-1]
    if text.endswith(("!", "?")):
        return text[:-1] + "."
    return text + "."


def deranged_random_negative(records: list[dict[str, Any]], seed: int) -> dict[str, str]:
    rng = random.Random(seed)
    ids = [str(row["subset_id"]) for row in records]
    captions = {str(row["subset_id"]): first_caption(row, "positive")[0] for row in records}
    pools: dict[tuple[str, str], list[str]] = defaultdict(list)
    for row in records:
        pools[(str(row.get("source") or ""), str(row.get("stress_type") or ""))].append(str(row["subset_id"]))
    assignment: dict[str, str] = {}
    all_ids = list(ids)
    for sid in ids:
        row = next(item for item in records if str(item["subset_id"]) == sid)
        current = captions.get(sid)
        same_cell = [
            other
            for other in pools[(str(row.get("source") or ""), str(row.get("stress_type") or ""))]
            if other != sid and captions.get(other) and captions.get(other) != current
        ]
        candidates = same_cell or [
            other for other in all_ids if other != sid and captions.get(other) and captions.get(other) != current
        ]
        if not candidates:
            candidates = [other for other in all_ids if other != sid and captions.get(other)]
        if not candidates:
            continue
        assignment[sid] = captions[rng.choice(candidates)]
    return assignment


def enrich_missing_controls(records: list[dict[str, Any]], config: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    controls = config.get("controls", {}) or {}
    synth_lexical = as_bool(controls.get("synthesize_missing_lexical", False))
    synth_random = as_bool(controls.get("synthesize_missing_random_negative", False))
    random_map = deranged_random_negative(records, int(config.get("seed", 42))) if synth_random else {}
    enriched: list[dict[str, Any]] = []
    audit: list[dict[str, Any]] = []
    for row in records:
        new_row = dict(row)
        sid = str(row["subset_id"])
        positive, _ = first_caption(row, "positive")
        lexical, lexical_field = first_caption(row, "lexical_control")
        if not lexical and synth_lexical and positive:
            lexical = lexical_surface_control(positive)
            new_row["lexical_control_caption"] = lexical
            lexical_field = "synthetic_punctuation_surface"
            audit.append(
                {
                    "subset_id": sid,
                    "control_type": "lexical_control",
                    "strategy": controls.get("lexical_strategy", "punctuation_surface"),
                    "source_field": "positive_caption",
                    "generated_caption": lexical,
                }
            )
        random_caption, random_field = first_caption(row, "random_negative")
        if not random_caption and synth_random and sid in random_map:
            random_caption = random_map[sid]
            new_row["random_negative_caption"] = random_caption
            random_field = "synthetic_deterministic_derangement"
            audit.append(
                {
                    "subset_id": sid,
                    "control_type": "random_negative",
                    "strategy": controls.get("random_negative_strategy", "deterministic_cross_source_derangement"),
                    "source_field": "positive_caption_other_sample",
                    "generated_caption": random_caption,
                }
            )
        new_row.setdefault("metadata", row.get("metadata") or {})
        enriched.append(new_row)
    return enriched, audit


def control_availability(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        groups[("global", "", "")].append(row)
        groups[("source", str(row.get("source") or ""), "")].append(row)
        groups[("stress_type", "", str(row.get("stress_type") or ""))].append(row)
    rows = []
    for (scope, source, stress_type), group in sorted(groups.items()):
        rows.append(
            {
                "scope": scope,
                "source": source,
                "stress_type": stress_type,
                "total_samples": len(group),
                "preserve_available_count": sum(bool(first_caption(row, "preserve")[0]) for row in group),
                "lexical_available_count": sum(bool(first_caption(row, "lexical_control")[0]) for row in group),
                "random_negative_available_count": sum(bool(first_caption(row, "random_negative")[0]) for row in group),
            }
        )
    return rows


def choose_records(records: list[dict[str, Any]], labels: list[dict[str, Any]], config: dict[str, Any], args: argparse.Namespace) -> list[dict[str, Any]]:
    label_map = {row["subset_id"]: row for row in labels}
    enriched = [{**row, **label_map[row["subset_id"]]} for row in records if row.get("subset_id") in label_map]
    if args.debug_max_samples:
        return deterministic_stratified_sample(enriched, int(args.debug_max_samples), int(config.get("seed", 42)), ("source", "stress_type", "behavior_group"))
    return enriched


def build_condition_rows(records: list[dict[str, Any]], config: dict[str, Any]) -> list[dict[str, Any]]:
    probe = config.get("probe", {}) or {}
    template = str(probe["template"])
    prompt_version = str(probe.get("prompt_version", "ab_forced_choice_decision_v1"))
    rows = []
    for record in records:
        for condition_name, cfg in (config.get("conditions", {}) or {}).items():
            if not as_bool(cfg.get("enabled", True)):
                continue
            cap_a, field_a = first_caption(record, str(cfg.get("caption_A")))
            cap_b, field_b = first_caption(record, str(cfg.get("caption_B")))
            if not cap_a or not cap_b:
                if as_bool(cfg.get("skip_if_missing", False)):
                    continue
                continue
            prompt = template.format(caption_A=cap_a, caption_B=cap_b)
            rows.append(
                {
                    "subset_id": record["subset_id"],
                    "original_sample_id": record.get("original_sample_id"),
                    "source": record.get("source"),
                    "stress_type": record.get("stress_type"),
                    "behavior_group": record.get("behavior_group"),
                    "image_id": record.get("image_id"),
                    "image_path": record.get("image_path"),
                    "condition_name": condition_name,
                    "caption_A_type": cfg.get("caption_A"),
                    "caption_B_type": cfg.get("caption_B"),
                    "caption_A_field": field_a,
                    "caption_B_field": field_b,
                    "caption_A": cap_a,
                    "caption_B": cap_b,
                    "expected_choice": cfg.get("expected_choice"),
                    "expected_semantic_label": cfg.get("expected_semantic_label"),
                    "treat_as_accuracy": as_bool(cfg.get("treat_as_accuracy", cfg.get("expected_choice") is not None)),
                    "prompt_text": prompt,
                    "prompt_version": prompt_version,
                    "prompt_hash": prompt_hash(prompt),
                }
            )
    return rows


def validate_output_cache(metadata_path: Path, expected_hash: str, config: dict[str, Any], *, overwrite: bool) -> None:
    if overwrite or not metadata_path.exists():
        return
    cache = config.get("cache", {}) or {}
    if not as_bool(cache.get("require_config_hash_match", True)):
        return
    hashes = {str(row.get("config_hash") or "") for row in load_jsonl(metadata_path) if row.get("config_hash")}
    if hashes and hashes != {expected_hash} and as_bool(cache.get("fail_on_cache_config_mismatch", True)):
        raise ValueError(f"E3 cache config hash mismatch: existing={sorted(hashes)} expected={expected_hash}")


def load_reusable_e2b(prompt_rows: list[dict[str, Any]], config: dict[str, Any], cfg_hash: str) -> tuple[list[np.ndarray], list[dict[str, Any]], list[dict[str, Any]], set[tuple[str, str]], list[str]]:
    e2b_dir = Path(config["e2b_output_dir"])
    vector_path = e2b_dir / "decision_vectors.npy"
    metadata_path = e2b_dir / "decision_vectors_metadata.jsonl"
    logit_path = e2b_dir / "ab_logit_margins.csv"
    if not vector_path.exists() or not metadata_path.exists():
        return [], [], [], set(), ["E2B vectors unavailable; recomputing matching conditions"]
    e2b_vectors = np.load(vector_path, mmap_mode="r")
    e2b_logits = read_csv_rows(logit_path)
    logit_lookup = {(row.get("subset_id"), row.get("condition_name")): row for row in e2b_logits}
    desired = {(row["subset_id"], row["condition_name"]): row for row in prompt_rows}
    reused_vectors: list[np.ndarray] = []
    reused_meta: list[dict[str, Any]] = []
    reused_logits: list[dict[str, Any]] = []
    reused_keys: set[tuple[str, str]] = set()
    warnings: list[str] = []
    layer = int(config.get("probe", {}).get("layer", 35))
    site = str(config.get("probe", {}).get("representation_site", "pre_answer_token"))
    for row in iter_jsonl(metadata_path):
        mapped = E2B_CONDITION_MAP.get(str(row.get("condition_name")))
        if not mapped:
            continue
        key = (str(row.get("subset_id")), mapped)
        prompt_row = desired.get(key)
        if not prompt_row:
            continue
        if str(row.get("representation_site")) != site or int(row.get("layer_id", -1)) != layer:
            continue
        if row.get("prompt_hash") != prompt_row.get("prompt_hash"):
            warnings.append(f"prompt hash mismatch for reused E2B row {key}")
            continue
        source_idx = int(row["row_index"])
        vector = detached_vector(e2b_vectors[source_idx])
        reused_vectors.append(vector)
        logit = logit_lookup.get((row.get("subset_id"), row.get("condition_name")), {})
        reused_logits.append({**logit, "condition_name": mapped, "config_hash": cfg_hash, "reused_from_e2b": True})
        reused_meta.append(
            {
                **prompt_row,
                "model_alias": config.get("model", {}).get("model_alias"),
                "adapter_type": config.get("model", {}).get("adapter_type", "generative_mllm"),
                "representation_site": site,
                "layer": layer,
                "layer_id": layer,
                "vector_dim": int(vector.shape[-1]),
                "vector_index": -1,
                "row_index": -1,
                "config_hash": cfg_hash,
                "raw_output": logit.get("raw_output"),
                "parsed_choice": logit.get("parsed_choice"),
                "parse_status": logit.get("parse_status"),
                "logit_A": logit.get("logit_A"),
                "logit_B": logit.get("logit_B"),
                "A_minus_B_margin": logit.get("A_minus_B_margin"),
                "reused_from_e2b": True,
            }
        )
        reused_keys.add(key)
    return reused_vectors, reused_meta, reused_logits, reused_keys, warnings


def read_csv_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []

    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def detached_vector(vector: np.ndarray) -> np.ndarray:
    return np.asarray(vector, dtype=np.float32).copy()


def extract_missing_rows(prompt_rows: list[dict[str, Any]], config: dict[str, Any], args: argparse.Namespace, cfg_hash: str, skip_keys: set[tuple[str, str]]) -> tuple[list[np.ndarray], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    missing = [row for row in prompt_rows if (row["subset_id"], row["condition_name"]) not in skip_keys]
    if not missing or args.dry_run:
        return [], [], [], []
    progress_path = Path(config["output_dir"]) / "e3_progress.log"
    append_progress(progress_path, "extraction_started", prompts_total=len(missing), reused_prompts=len(skip_keys))
    model_cfg = dict(config.get("model", {}) or {})
    if args.model_alias:
        model_cfg["model_alias"] = args.model_alias
    model = resolve_generative_model(model_cfg)
    model.load()
    layer = int(config.get("probe", {}).get("layer", 35))
    site = str(config.get("probe", {}).get("representation_site", "pre_answer_token"))
    a_id, b_id, token_warning = ab_token_ids(model)
    vectors: list[np.ndarray] = []
    metadata: list[dict[str, Any]] = []
    logits: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    iterator = tqdm(missing, desc="E3 decision-state extraction", unit="prompt", disable=not progress_enabled(args))
    start_time = time.time()
    for idx, row in enumerate(iterator, start=1):
        try:
            image = load_image(row["image_path"])
            logit_values, pre_states, logit_error = model_forward_logits(model, image, row["prompt_text"], [layer])
            if site == "generated_answer_token":
                raw_output, parsed, _, generation_warning = generate_output_and_states(model, image, row["prompt_text"], int(config.get("model", {}).get("max_new_tokens", 4)), [layer])
            else:
                raw_output = ""
                parsed = {
                    "parsed_choice": None,
                    "parse_status": "skipped",
                    "parse_reason": f"generation skipped for {site}",
                }
                generation_warning = f"generation skipped for {site}; using forward logits only"
            if pre_states is None:
                raise RuntimeError(logit_error or "missing pre-answer hidden state")
            vector = detached_vector(pool_from_array(pre_states.get_layer(layer), site))
            logit_row = ab_logit_row(row, logit_values, a_id, b_id, raw_output, parsed, "; ".join(part for part in (token_warning, logit_error, generation_warning) if part), cfg_hash)
            vectors.append(vector)
            logits.append(logit_row)
            metadata.append(
                {
                    **row,
                    "model_alias": model_cfg.get("model_alias"),
                    "adapter_type": model_cfg.get("adapter_type", "generative_mllm"),
                    "representation_site": site,
                    "layer": layer,
                    "layer_id": layer,
                    "vector_dim": int(vector.shape[-1]),
                    "vector_index": -1,
                    "row_index": -1,
                    "config_hash": cfg_hash,
                    "raw_output": raw_output,
                    "parsed_choice": parsed.get("parsed_choice"),
                    "parse_status": parsed.get("parse_status"),
                    "logit_A": logit_row.get("logit_A"),
                    "logit_B": logit_row.get("logit_B"),
                    "A_minus_B_margin": logit_row.get("A_minus_B_margin"),
                    "reused_from_e2b": False,
                }
            )
            if idx % 25 == 0:
                gc.collect()
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
            if idx == 1 or idx % 100 == 0 or idx == len(missing):
                elapsed = time.time() - start_time
                rate = idx / elapsed if elapsed > 0 else 0.0
                remaining = len(missing) - idx
                eta = remaining / rate if rate > 0 else None
                append_progress(
                    progress_path,
                    "running" if idx < len(missing) else "extraction_complete",
                    prompts=f"{idx}/{len(missing)}",
                    pct=round(100.0 * idx / max(1, len(missing)), 2),
                    subset_id=row.get("subset_id"),
                    condition=row.get("condition_name"),
                    vectors=len(metadata),
                    failures=len(failures),
                    elapsed=f"{elapsed:.1f}s",
                    eta="" if eta is None else f"{eta:.1f}s",
                )
        except Exception as exc:
            failures.append({"subset_id": row.get("subset_id"), "condition_name": row.get("condition_name"), "error": str(exc)})
            append_progress(progress_path, "failure", subset_id=row.get("subset_id"), condition=row.get("condition_name"), error=str(exc)[:200], failures=len(failures))
    append_progress(progress_path, "extraction_closed", prompts=len(missing), vectors=len(metadata), failures=len(failures))
    return vectors, metadata, logits, failures


def finalize_vectors(vectors: list[np.ndarray], metadata: list[dict[str, Any]]) -> np.ndarray:
    for idx, row in enumerate(metadata):
        row["vector_index"] = idx
        row["row_index"] = idx
    return np.vstack(vectors).astype(np.float32) if vectors else np.zeros((0, 0), dtype=np.float32)


def vectors_by_condition(vectors: np.ndarray, metadata: list[dict[str, Any]], subset_ids: set[str] | None = None) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for row in metadata:
        if subset_ids is not None and row.get("subset_id") not in subset_ids:
            continue
        groups[str(row.get("condition_name"))].append(int(row["vector_index"]))
    return groups


def attempted_parse_rate(rows: Iterable[dict[str, Any]]) -> float | None:
    """Return parse accuracy only for rows where text parsing was attempted."""
    attempted = [row for row in rows if row.get("parse_status") in {"valid", "invalid", "ambiguous"}]
    return mean(1.0 if row.get("parse_status") == "valid" else 0.0 for row in attempted)


def condition_metric_rows(vectors: np.ndarray, metadata: list[dict[str, Any]], logits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups = vectors_by_condition(vectors, metadata)
    logit_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in logits:
        logit_groups[str(row.get("condition_name"))].append(row)
    rows = []
    for condition, indices in sorted(groups.items()):
        matrix = np.asarray(vectors[indices], dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1)
        row = {
            "condition_group": condition,
            "condition_name": condition,
            "n_vectors": len(indices),
            "mean_activation_norm": float(np.mean(norms)) if len(norms) else None,
            "std_activation_norm": float(np.std(norms)) if len(norms) else None,
            "mean_A_minus_B_margin": mean(item.get("A_minus_B_margin") for item in logit_groups.get(condition, [])),
            "std_A_minus_B_margin": None,
            "parse_rate": attempted_parse_rate(logit_groups.get(condition, [])),
        }
        margins = [float(item["A_minus_B_margin"]) for item in logit_groups.get(condition, []) if item.get("A_minus_B_margin") not in (None, "")]
        row["std_A_minus_B_margin"] = float(np.std(margins)) if margins else None
        row.update(compression_row(matrix))
        rows.append(row)
    return rows


def grouped_matrix(vectors: np.ndarray, metadata: list[dict[str, Any]], condition_group: str, subset_ids: set[str]) -> np.ndarray | None:
    conditions = GROUP_CONDITIONS[condition_group]
    indices = [
        int(row["vector_index"])
        for row in metadata
        if row.get("subset_id") in subset_ids and row.get("condition_name") in conditions
    ]
    if not indices:
        return None
    return np.asarray(vectors[indices], dtype=np.float32)


def per_sample_group_vectors(vectors: np.ndarray, metadata: list[dict[str, Any]], subset_ids: set[str], group: str) -> dict[str, np.ndarray]:
    conditions = set(GROUP_CONDITIONS[group])
    by_id: dict[str, list[np.ndarray]] = defaultdict(list)
    for row in metadata:
        sid = str(row.get("subset_id"))
        if sid in subset_ids and row.get("condition_name") in conditions:
            by_id[sid].append(np.asarray(vectors[int(row["vector_index"])], dtype=np.float32))
    return {sid: np.mean(np.vstack(items), axis=0).astype(np.float32) for sid, items in by_id.items() if items}


def selectivity_row(vectors: np.ndarray, metadata: list[dict[str, Any]], records: list[dict[str, Any]], *, scope: str, group_value: str, control: str) -> dict[str, Any]:
    subset_ids = {str(row["subset_id"]) for row in records}
    stress_matrix = grouped_matrix(vectors, metadata, "structured_stress", subset_ids)
    control_matrix = grouped_matrix(vectors, metadata, control, subset_ids)
    base = {"scope": scope, "group": group_value, "control": control, "n_samples": len(subset_ids)}
    if stress_matrix is None or control_matrix is None or len(stress_matrix) < 2 or len(control_matrix) < 2:
        return {**base, "available": False}
    stress_c = compression_row(stress_matrix)
    control_c = compression_row(control_matrix)
    stress_by_id = per_sample_group_vectors(vectors, metadata, subset_ids, "structured_stress")
    control_by_id = per_sample_group_vectors(vectors, metadata, subset_ids, control)
    common = sorted(set(stress_by_id) & set(control_by_id))
    return {
        **base,
        "available": True,
        "n_common": len(common),
        f"distance_gap_stress_minus_{control}": mean(cosine_distance(stress_by_id[sid], control_by_id[sid]) for sid in common),
        f"centered_cosine_gap_stress_minus_{control}": mean(centered_cosine_distance(stress_by_id[sid], control_by_id[sid]) for sid in common),
        f"l2_gap_stress_minus_{control}": mean(l2_distance(stress_by_id[sid], control_by_id[sid]) for sid in common),
        f"delta_norm_gap_stress_minus_{control}": mean(np.linalg.norm(stress_by_id[sid]) - np.linalg.norm(control_by_id[sid]) for sid in common),
        f"pc1_gap_stress_minus_{control}": stress_c["pc1_variance_ratio"] - control_c["pc1_variance_ratio"],
        f"pr_drop_stress_minus_{control}": control_c["participation_ratio"] - stress_c["participation_ratio"],
        f"effective_rank_drop_stress_minus_{control}": control_c["effective_rank"] - stress_c["effective_rank"],
        f"k90_drop_stress_minus_{control}": control_c["k90"] - stress_c["k90"],
        "stress_pc1": stress_c["pc1_variance_ratio"],
        "control_pc1": control_c["pc1_variance_ratio"],
    }


def selectivity_rows(vectors: np.ndarray, metadata: list[dict[str, Any]], records: list[dict[str, Any]], *, scope: str, group_field: str | None = None) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        key = str(row.get(group_field) or "overall") if group_field else "overall"
        grouped[key].append(row)
    rows = []
    controls = ["preserve", "lexical", "random_negative"]
    for key, subset in sorted(grouped.items()):
        for control in controls:
            rows.append(selectivity_row(vectors, metadata, subset, scope=scope, group_value=key, control=control))
    return rows


def position_control_rows(vectors: np.ndarray, metadata: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for a, b, label in [
        ("structured_stress_original", "structured_stress_swapped", "stress_original_vs_swapped"),
        ("preserve_original", "preserve_swapped", "preserve_original_vs_swapped"),
    ]:
        ids = {
            str(row.get("subset_id"))
            for row in metadata
            if row.get("condition_name") in {a, b}
        }
        a_by_id = per_sample_group_vectors(vectors, metadata, ids, "structured_stress" if a.startswith("structured") else "preserve")
        # Compute order-specific compression and a simple paired distance.
        a_indices = [int(row["vector_index"]) for row in metadata if row.get("condition_name") == a]
        b_indices = [int(row["vector_index"]) for row in metadata if row.get("condition_name") == b]
        common = sorted(
            {str(row.get("subset_id")) for row in metadata if row.get("condition_name") == a}
            & {str(row.get("subset_id")) for row in metadata if row.get("condition_name") == b}
        )
        lookup = {(row.get("subset_id"), row.get("condition_name")): np.asarray(vectors[int(row["vector_index"])], dtype=np.float32) for row in metadata}
        comp_a = compression_row(np.asarray(vectors[a_indices], dtype=np.float32)) if len(a_indices) >= 2 else {}
        comp_b = compression_row(np.asarray(vectors[b_indices], dtype=np.float32)) if len(b_indices) >= 2 else {}
        rows.append(
            {
                "comparison": label,
                "condition_a": a,
                "condition_b": b,
                "n_common": len(common),
                "mean_cosine_distance": mean(cosine_distance(lookup[(sid, a)], lookup[(sid, b)]) for sid in common),
                "pc1_a": comp_a.get("pc1_variance_ratio"),
                "pc1_b": comp_b.get("pc1_variance_ratio"),
                "pc1_difference": None if not comp_a or not comp_b else comp_a["pc1_variance_ratio"] - comp_b["pc1_variance_ratio"],
                "effective_rank_a": comp_a.get("effective_rank"),
                "effective_rank_b": comp_b.get("effective_rank"),
                "effective_rank_difference": None if not comp_a or not comp_b else comp_a["effective_rank"] - comp_b["effective_rank"],
                "activation_norm_a": mean(np.linalg.norm(vectors[idx]) for idx in a_indices),
                "activation_norm_b": mean(np.linalg.norm(vectors[idx]) for idx in b_indices),
            }
        )
    return rows


def pick_metric(row: dict[str, Any], control: str, name: str) -> Any:
    return row.get(f"{name}_stress_minus_{control}")


def determine_status(correct_rows: list[dict[str, Any]], availability: list[dict[str, Any]], warnings: list[str]) -> str:
    preserve = next((row for row in correct_rows if row.get("control") == "preserve"), {})
    lexical = next((row for row in correct_rows if row.get("control") == "lexical"), {})
    dist = float(preserve.get("distance_gap_stress_minus_preserve") or 0.0)
    pc1 = float(preserve.get("pc1_gap_stress_minus_preserve") or 0.0)
    rank = float(preserve.get("effective_rank_drop_stress_minus_preserve") or 0.0)
    lexical_available = bool(lexical.get("available"))
    lexical_ok = not lexical_available or float(lexical.get("distance_gap_stress_minus_lexical") or 0.0) > 0.0
    if dist > 1e-4 and (pc1 > 0 or rank > 0) and lexical_ok:
        return "PASS_WITH_WARNINGS" if warnings or not lexical_available else "PASS"
    if dist > 1e-4 or pc1 > 0 or rank > 0:
        return "PASS_WITH_WARNINGS"
    return "FAIL"


def write_report(path: Path, config: dict[str, Any], availability: list[dict[str, Any]], labels: list[dict[str, Any]], correct_rows: list[dict[str, Any]], position_rows: list[dict[str, Any]], warnings: list[str], status: str) -> None:
    counts = Counter(row.get("behavior_group") for row in labels)
    global_avail = next((row for row in availability if row["scope"] == "global"), {})
    preserve = next((row for row in correct_rows if row.get("control") == "preserve"), {})
    lexical = next((row for row in correct_rows if row.get("control") == "lexical"), {})
    lines = [
        "# E3 Stress Specificity / Selectivity Control Report",
        "",
        "## Overview",
        "",
        f"- model: `{config.get('model', {}).get('model_alias')}`",
        f"- subset path: `{config.get('subset_path')}`",
        f"- behavior path: `{config.get('e1_behavior_path')}`",
        f"- E2B output path: `{config.get('e2b_output_dir')}`",
        f"- representation_site: `{config.get('probe', {}).get('representation_site')}`",
        f"- layer: `{config.get('probe', {}).get('layer')}`",
        f"- prompt version: `{config.get('probe', {}).get('prompt_version')}`",
        "",
        "## Control Availability",
        "",
        f"- preserve: `{global_avail.get('preserve_available_count')}`",
        f"- lexical: `{global_avail.get('lexical_available_count')}`",
        f"- random_negative: `{global_avail.get('random_negative_available_count')}`",
        "",
        "## Behavior Group Recap",
        "",
        f"- strict_correct: `{counts.get('strict_correct', 0)}`",
        f"- one_side_correct: `{counts.get('one_side_correct', 0)}`",
        f"- both_wrong: `{counts.get('both_wrong', 0)}`",
        "",
        "## Correct-Only Selectivity",
        "",
        f"- stress vs preserve distance gap: `{preserve.get('distance_gap_stress_minus_preserve')}`",
        f"- stress vs preserve PC1 gap: `{preserve.get('pc1_gap_stress_minus_preserve')}`",
        f"- stress vs preserve rank drop: `{preserve.get('effective_rank_drop_stress_minus_preserve')}`",
        f"- stress vs lexical distance gap: `{lexical.get('distance_gap_stress_minus_lexical', 'NOT_AVAILABLE')}`",
        f"- stress vs lexical PC1 gap: `{lexical.get('pc1_gap_stress_minus_lexical', 'NOT_AVAILABLE')}`",
        f"- stress vs lexical rank drop: `{lexical.get('effective_rank_drop_stress_minus_lexical', 'NOT_AVAILABLE')}`",
        "",
        "## Position Control",
        "",
    ]
    for row in position_rows:
        lines.append(f"- {row.get('comparison')}: mean cosine `{row.get('mean_cosine_distance')}`")
    lines.extend(["", "## Warnings", ""])
    lines.extend([f"- {warning}" for warning in warnings] or ["- none"])
    lines.extend(["", "## Decision", "", f"`{status}`", "", "## Recommended Next Step", ""])
    if status == "PASS":
        lines.append("Run E4 Layerwise / Directional Structure using the same pairwise decision-state probe.")
    elif status == "PASS_WITH_WARNINGS":
        lines.append("Inspect source-specific slices and decide whether E4 should focus on robust slices.")
    else:
        lines.append("Do not run intervention yet; revisit controls or model choice.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_latex(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["\\begin{tabular}{" + "l" * len(columns) + "}", " & ".join(columns) + " \\\\", "\\hline"]
    for row in rows:
        lines.append(" & ".join(str(row.get(column, "")) for column in columns) + " \\\\")
    lines.append("\\end{tabular}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_plots(paths: dict[str, Path], correct_rows: list[dict[str, Any]], condition_rows: list[dict[str, Any]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    if "plot_selectivity_correct_only" in paths:
        rows = [row for row in correct_rows if row.get("available")]
        labels = [row["control"] for row in rows]
        values = [float(row.get(f"distance_gap_stress_minus_{row['control']}") or 0.0) for row in rows]
        paths["plot_selectivity_correct_only"].parent.mkdir(parents=True, exist_ok=True)
        plt.figure(figsize=(6, 4))
        plt.bar(labels, values)
        plt.ylabel("Distance")
        plt.tight_layout()
        plt.savefig(paths["plot_selectivity_correct_only"], dpi=160)
        plt.close()
    if "plot_pc1_by_condition" in paths:
        labels = [row["condition_name"] for row in condition_rows]
        values = [float(row.get("pc1_variance_ratio") or 0.0) for row in condition_rows]
        paths["plot_pc1_by_condition"].parent.mkdir(parents=True, exist_ok=True)
        plt.figure(figsize=(8, 4))
        plt.bar(labels, values)
        plt.xticks(rotation=45, ha="right")
        plt.ylabel("PC1")
        plt.tight_layout()
        plt.savefig(paths["plot_pc1_by_condition"], dpi=160)
        plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--debug-max-samples", type=int)
    parser.add_argument("--enable-random-negative", action="store_true")
    parser.add_argument("--disable-lexical", action="store_true")
    parser.add_argument("--model-alias")
    parser.add_argument("--layer", type=int)
    parser.add_argument("--representation-site")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config)
    config = read_config(config_path)
    if args.model_alias:
        config.setdefault("model", {})["model_alias"] = args.model_alias
    if args.layer is not None:
        config.setdefault("probe", {})["layer"] = args.layer
    if args.representation_site:
        config.setdefault("probe", {})["representation_site"] = args.representation_site
    if args.enable_random_negative:
        config["conditions"]["random_negative_original"]["enabled"] = True
        config["conditions"]["random_negative_swapped"]["enabled"] = True
    if args.disable_lexical:
        config["conditions"]["lexical_original"]["enabled"] = False
        config["conditions"]["lexical_swapped"]["enabled"] = False
    output_dir = Path(config["output_dir"])
    paths = output_paths(output_dir, config.get("reports", {}))
    overwrite = args.overwrite or as_bool(config.get("overwrite", False))
    ensure_writable(paths, overwrite, args.dry_run)
    if not args.dry_run:
        paths["progress_log"].parent.mkdir(parents=True, exist_ok=True)
        paths["progress_log"].write_text("", encoding="utf-8")
    cfg_hash = config_hash(config)
    validate_output_cache(paths["decision_state_metadata"], cfg_hash, config, overwrite=overwrite)

    subset = attach_resolved_image_paths(load_jsonl(Path(config["subset_path"])), config)
    behavior = load_jsonl(Path(config["e1_behavior_path"]))
    validate_subset_behavior_alignment(subset, behavior, args.debug_max_samples is None)
    labels = create_behavior_pair_labels(behavior)
    records = choose_records(subset, labels, config, args)
    records, generated_control_rows = enrich_missing_controls(records, config)
    prompt_rows = build_condition_rows(records, config)
    availability = control_availability(records)
    if not any(row["scope"] == "global" and row["preserve_available_count"] > 0 for row in availability):
        raise ValueError("E3 requires preserve controls, but none were found")

    if not args.dry_run:
        append_progress(paths["progress_log"], "started", records=len(records), prompts=len(prompt_rows), layer=config.get("probe", {}).get("layer"), site=config.get("probe", {}).get("representation_site"))
    reused_vectors, reused_meta, reused_logits, reused_keys, warnings = load_reusable_e2b(prompt_rows, config, cfg_hash)
    if not args.dry_run:
        append_progress(paths["progress_log"], "e2b_reuse_done", reused_rows=len(reused_meta), reused_keys=len(reused_keys), warnings=len(warnings))
    new_vectors, new_meta, new_logits, failures = extract_missing_rows(prompt_rows, config, args, cfg_hash, reused_keys)
    all_vectors_list = reused_vectors + new_vectors
    all_meta = reused_meta + new_meta
    all_logits = reused_logits + new_logits
    if not args.dry_run:
        append_progress(paths["progress_log"], "finalize_vectors_started", vectors=len(all_vectors_list), metadata_rows=len(all_meta))
    vectors = finalize_vectors(all_vectors_list, all_meta)
    if not args.dry_run:
        append_progress(paths["progress_log"], "finalize_vectors_done", shape="x".join(str(dim) for dim in vectors.shape))

    label_rows = [{key: row.get(key) for key in ("subset_id", "original_correct", "swapped_correct", "strict_swap_robust_correct", "one_side_correct", "both_wrong", "avg_pair_correct", "behavior_group")} for row in labels if row.get("subset_id") in {record["subset_id"] for record in records}]
    condition_rows = condition_metric_rows(vectors, all_meta, all_logits) if len(all_meta) else []
    overall_rows = selectivity_rows(vectors, all_meta, records, scope="overall")
    correct_records = [row for row in records if row.get("behavior_group") == "strict_correct"]
    correct_rows = selectivity_rows(vectors, all_meta, correct_records, scope="correct_only")
    behavior_rows = selectivity_rows(vectors, all_meta, records, scope="behavior_group", group_field="behavior_group")
    source_rows = selectivity_rows(vectors, all_meta, correct_records, scope="source", group_field="source")
    stress_rows = selectivity_rows(vectors, all_meta, correct_records, scope="stress_type", group_field="stress_type")
    position_rows = position_control_rows(vectors, all_meta) if len(all_meta) else []
    global_avail = next((row for row in availability if row["scope"] == "global"), {})
    if as_bool(config.get("warnings", {}).get("warn_if_no_lexical_controls", True)) and int(global_avail.get("lexical_available_count") or 0) == 0:
        warnings.append("No lexical controls available; lexical selectivity is NOT_AVAILABLE")
    parse_rate = attempted_parse_rate(all_logits)
    if parse_rate is not None and parse_rate < 1.0 - float(config.get("warnings", {}).get("max_parse_failure_rate", 0.05)):
        warnings.append(f"High parse failure rate: {1.0 - parse_rate}")
    status = determine_status(correct_rows, availability, warnings)

    if not args.dry_run:
        paths["decision_state_vectors"].parent.mkdir(parents=True, exist_ok=True)
        np.save(paths["decision_state_vectors"], vectors)
        write_csv(paths["behavior_group_labels"], label_rows)
        write_csv(paths["control_condition_availability"], availability)
        write_csv(paths["generated_control_captions"], generated_control_rows)
        write_jsonl(paths["decision_state_metadata"], all_meta)
        write_csv(paths["selectivity_metrics_by_condition"], condition_rows + overall_rows)
        write_csv(paths["correct_only_selectivity"], correct_rows)
        write_csv(paths["behavior_group_selectivity"], behavior_rows)
        write_csv(paths["source_breakdown"], source_rows)
        write_csv(paths["stress_type_breakdown"], stress_rows)
        write_csv(paths["position_control_summary"], position_rows)
        write_jsonl(paths["extraction_failures"], failures)
        write_report(paths["report"], config, availability, label_rows, correct_rows, position_rows, warnings, status)
        if "latex_correct_only" in paths:
            write_latex(paths["latex_correct_only"], correct_rows, ["control", "distance_gap_stress_minus_preserve", "pc1_gap_stress_minus_preserve", "effective_rank_drop_stress_minus_preserve"])
        if "latex_stress_type" in paths:
            write_latex(paths["latex_stress_type"], stress_rows, ["group", "control", "n_common", "distance_gap_stress_minus_preserve"])
        write_plots(paths, correct_rows, condition_rows)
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
                "e2b_output_dir": config.get("e2b_output_dir"),
                "model_alias": config.get("model", {}).get("model_alias"),
                "adapter_type": config.get("model", {}).get("adapter_type"),
                "seed": config.get("seed"),
                "prompt_version": config.get("probe", {}).get("prompt_version"),
                "representation_site": config.get("probe", {}).get("representation_site"),
                "layer": config.get("probe", {}).get("layer"),
                "enabled_conditions": [name for name, cfg in config.get("conditions", {}).items() if as_bool(cfg.get("enabled", True))],
                "generated_control_count": len(generated_control_rows),
                "debug_mode": bool(args.debug_max_samples),
                "output_paths": {key: str(value) for key, value in paths.items()},
                "reused_e2b_rows": len(reused_meta),
                "computed_rows": len(new_meta),
                "failures": failures,
                "warnings": warnings,
                "status": status,
            },
        )
        append_progress(paths["progress_log"], "outputs_written", status=status)

    counts = Counter(row.get("behavior_group") for row in records)
    preserve = next((row for row in correct_rows if row.get("control") == "preserve"), {})
    lexical = next((row for row in correct_rows if row.get("control") == "lexical"), {})
    stress_pos = next((row for row in position_rows if row.get("comparison") == "stress_original_vs_swapped"), {})
    preserve_pos = next((row for row in position_rows if row.get("comparison") == "preserve_original_vs_swapped"), {})
    print("E3 Stress Specificity / Selectivity Control completed.")
    print("\nModel:")
    print(config.get("model", {}).get("model_alias"))
    print("\nSamples:")
    print(f"- total subset_ids: {len(records)}")
    print(f"- strict_correct: {counts.get('strict_correct', 0)}")
    print(f"- one_side_correct: {counts.get('one_side_correct', 0)}")
    print(f"- both_wrong: {counts.get('both_wrong', 0)}")
    print("\nControl availability:")
    print(f"- preserve: {global_avail.get('preserve_available_count')}")
    print(f"- lexical: {global_avail.get('lexical_available_count')}")
    print(f"- random_negative: {global_avail.get('random_negative_available_count')}")
    print("\nCorrect-only selectivity:")
    print(f"- stress_vs_preserve distance gap: {preserve.get('distance_gap_stress_minus_preserve')}")
    print(f"- stress_vs_preserve PC1 gap: {preserve.get('pc1_gap_stress_minus_preserve')}")
    print(f"- stress_vs_preserve rank drop: {preserve.get('effective_rank_drop_stress_minus_preserve')}")
    print(f"- stress_vs_lexical distance gap: {lexical.get('distance_gap_stress_minus_lexical', 'NOT_AVAILABLE')}")
    print(f"- stress_vs_lexical PC1 gap: {lexical.get('pc1_gap_stress_minus_lexical', 'NOT_AVAILABLE')}")
    print(f"- stress_vs_lexical rank drop: {lexical.get('effective_rank_drop_stress_minus_lexical', 'NOT_AVAILABLE')}")
    print("\nPosition control:")
    print(f"- stress original/swapped difference: {stress_pos.get('mean_cosine_distance')}")
    print(f"- preserve original/swapped difference: {preserve_pos.get('mean_cosine_distance')}")
    print(f"- position-balanced stress_vs_preserve gap: {preserve.get('distance_gap_stress_minus_preserve')}")
    print("\nBreakdown:")
    print(f"- source summary path: {paths['source_breakdown']}")
    print(f"- stress_type summary path: {paths['stress_type_breakdown']}")
    print("\nStatus:")
    print(status)
    print("\nRecommended next step:")
    if status == "PASS":
        print("If E3 passes, run E4 Layerwise / Directional Structure using the same pairwise decision-state probe.")
    elif status == "PASS_WITH_WARNINGS":
        print("Inspect source-specific slices and decide whether to run E4 on robust slices.")
    else:
        print("Do not run intervention yet; revisit controls or model choice.")


if __name__ == "__main__":
    main()
