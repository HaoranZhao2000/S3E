#!/usr/bin/env python3
"""Run E2: S3E behavior-latent decoupling on the fixed subset.

E2 tests whether correct external behavior can coexist with hidden internal
instability. It joins E1 behavior rows and E2 latent metrics by subset_id.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import yaml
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
from run_s3e_e1_behavior_baseline import canonical_model_alias, resolve_generative_model  # noqa: E402
CONDITIONS = {"positive", "preserve", "stress"}
PAIR_LABEL_FIELDS = [
    "subset_id",
    "original_correct",
    "swapped_correct",
    "strict_swap_robust_correct",
    "one_side_correct",
    "both_wrong",
    "avg_pair_correct",
    "swap_consistent",
    "behavior_group",
    "original_parse_status",
    "swapped_parse_status",
    "invalid_count",
]
VECTOR_METADATA_FIELDS = [
    "row_index",
    "subset_id",
    "original_sample_id",
    "source",
    "stress_type",
    "condition",
    "layer_id",
    "pooling_method",
    "vector_dim",
    "caption_type",
    "model_alias",
    "adapter_type",
    "image_id",
    "image_path",
    "prompt_version",
    "prompt_hash",
    "hidden_shape",
    "dtype",
    "device",
    "no_nan",
    "no_inf",
]


@dataclass
class LatentExtractionResult:
    vectors_path: Path
    metadata_rows: list[dict[str, Any]]
    layer_summary_rows: list[dict[str, Any]]
    failure_rows: list[dict[str, Any]]
    nan_count: int = 0
    inf_count: int = 0
    missing_preserve_count: int = 0
    layers: list[int] = field(default_factory=list)
    pooling_methods: list[str] = field(default_factory=list)
    vector_dim: int | None = None


@dataclass
class E2Outputs:
    pair_labels: list[dict[str, Any]]
    latent_metric_rows: list[dict[str, Any]]
    pairwise_rows: list[dict[str, Any]]
    gap_rows: list[dict[str, Any]]
    crash_rows: list[dict[str, Any]]
    joined_rows: list[dict[str, Any]]
    correct_only_rows: list[dict[str, Any]]
    behavior_group_rows: list[dict[str, Any]]
    source_rows: list[dict[str, Any]]
    stress_type_rows: list[dict[str, Any]]
    correlation_rows: list[dict[str, Any]]
    warnings: list[str] = field(default_factory=list)


def progress_enabled(args: argparse.Namespace) -> bool:
    return not getattr(args, "dry_run", False) and not getattr(args, "no_progress", False) and sys.stderr.isatty()


def output_paths(output_dir: Path, write_plots: bool = True, write_latex: bool = True) -> dict[str, Path]:
    paths = {
        "pooled_vectors": output_dir / "latent_vectors" / "pooled_vectors.npy",
        "pooled_vectors_metadata": output_dir / "latent_vectors" / "pooled_vectors_metadata.jsonl",
        "latent_layer_summaries": output_dir / "latent_vectors" / "layer_summaries.csv",
        "latent_failures": output_dir / "latent_vectors" / "latent_extraction_failures.jsonl",
        "latent_metric_by_layer_condition": output_dir / "latent_metric_by_layer_condition.csv",
        "latent_pairwise_distances": output_dir / "latent_pairwise_distances.csv",
        "stress_preserve_gaps": output_dir / "stress_preserve_gaps.csv",
        "crash_layer_summary": output_dir / "crash_layer_summary.csv",
        "behavior_pair_labels": output_dir / "behavior_pair_labels.csv",
        "behavior_latent_joined": output_dir / "behavior_latent_joined.csv",
        "correct_only_instability": output_dir / "correct_only_instability.csv",
        "behavior_group_comparison": output_dir / "behavior_group_comparison.csv",
        "source_breakdown": output_dir / "source_breakdown.csv",
        "stress_type_breakdown": output_dir / "stress_type_breakdown.csv",
        "correlation_analysis": output_dir / "behavior_latent_correlations.csv",
        "report": output_dir / "e2_behavior_latent_decoupling_report.md",
        "metadata": output_dir / "run_metadata.json",
    }
    if write_plots:
        paths.update(
            {
                "plot_layerwise_pc1": output_dir / "plots" / "layerwise_pc1.png",
                "plot_layerwise_pr": output_dir / "plots" / "layerwise_pr.png",
                "plot_layerwise_effective_rank": output_dir / "plots" / "layerwise_effective_rank.png",
                "plot_layerwise_distance_gap": output_dir / "plots" / "layerwise_distance_gap.png",
                "plot_correct_only": output_dir / "plots" / "correct_only_instability.png",
                "plot_behavior_group": output_dir / "plots" / "behavior_group_instability.png",
            }
        )
    if write_latex:
        paths.update(
            {
                "latex_correct_only": output_dir / "tables" / "correct_only_instability_latex.tex",
                "latex_behavior_group": output_dir / "tables" / "behavior_group_comparison_latex.tex",
                "latex_stress_type": output_dir / "tables" / "stress_type_breakdown_latex.tex",
            }
        )
    return paths


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def git_commit_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return ""


def prompt_for_caption(template: str, caption: str) -> str:
    return template.format(caption=caption)


PROMPT_VARIANT_TEMPLATES = {
    "single_caption_original": (
        "Given the image and the caption below, determine whether the caption accurately describes the image.\n"
        'Caption: "{caption}"'
    ),
    "yes_no_verification": (
        "Does the caption accurately describe the image?\n"
        'Caption: "{caption}"\n'
        "Answer Yes or No."
    ),
    "short_yes_no_verification": (
        'Caption: "{caption}"\n'
        "Does this caption match the image? Answer Yes or No."
    ),
}


def prompt_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def apply_e25_recommendation(config: dict[str, Any], recommendation: dict[str, Any]) -> dict[str, Any]:
    """Apply an E2.5 recommendation snippet to an E2 config copy."""
    updated = dict(config)
    updated["latent_prompt"] = dict(config.get("latent_prompt", {}) or {})
    updated["latent_extraction"] = dict(config.get("latent_extraction", {}) or {})
    updated["latent_metrics"] = dict(config.get("latent_metrics", {}) or {})

    prompt_variant = (recommendation.get("latent_prompt") or {}).get("prompt_variant")
    if prompt_variant:
        updated["latent_prompt"]["prompt_version"] = str(prompt_variant)
        if prompt_variant in PROMPT_VARIANT_TEMPLATES:
            updated["latent_prompt"]["template"] = PROMPT_VARIANT_TEMPLATES[prompt_variant]

    extraction = recommendation.get("latent_extraction") or {}
    representation_site = extraction.get("representation_site") or extraction.get("pooling_method")
    if representation_site:
        updated["latent_extraction"]["token_pooling"] = [str(representation_site)]
        updated["latent_extraction"]["preferred_pooling"] = str(representation_site)
        updated["latent_extraction"]["representation_site"] = str(representation_site)

    metrics = recommendation.get("latent_metrics") or {}
    if metrics:
        updated["latent_metrics"].update(metrics)
    updated["e25_recommendation"] = recommendation
    return updated


def construct_latent_inputs(
    records: list[dict[str, Any]],
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], int]:
    conditions = [condition for condition in config.get("conditions", ["positive", "preserve", "stress"]) if condition in CONDITIONS]
    extraction_cfg = config.get("latent_extraction", {}) or {}
    fail_positive_stress = as_bool(extraction_cfg.get("fail_on_missing_positive_or_stress", True))
    skip_missing_preserve = as_bool(extraction_cfg.get("skip_missing_preserve", False))
    prompt_cfg = config.get("latent_prompt", {}) or {}
    template = str(prompt_cfg.get("template", 'Caption: "{caption}"'))
    prompt_version = str(prompt_cfg.get("prompt_version", "s3e_single_caption_v1"))
    model_alias = config.get("model", {}).get("model_alias", "unknown")
    adapter_type = config.get("model", {}).get("adapter_type", "generative_mllm")
    inputs: list[dict[str, Any]] = []
    missing_preserve = 0

    for row in records:
        for condition in conditions:
            caption_field = f"{condition}_caption"
            caption = str(row.get(caption_field) or "").strip()
            if not caption:
                if condition == "preserve":
                    missing_preserve += 1
                    if skip_missing_preserve:
                        continue
                    inputs.append(
                        {
                            "subset_id": row.get("subset_id"),
                            "original_sample_id": row.get("original_sample_id"),
                            "source": row.get("source"),
                            "stress_type": row.get("stress_type"),
                            "image_id": row.get("image_id"),
                            "image_path": row.get("image_path"),
                            "model_alias": model_alias,
                            "adapter_type": adapter_type,
                            "condition": condition,
                            "caption_text": None,
                            "caption_type": condition,
                            "prompt_version": prompt_version,
                            "prompt_text": None,
                            "prompt_hash": None,
                            "missing": True,
                            "metadata": row.get("metadata") or {},
                        }
                    )
                    continue
                if fail_positive_stress:
                    raise ValueError(f"{row.get('subset_id')}: missing {caption_field}")
                continue
            text = prompt_for_caption(template, caption)
            inputs.append(
                {
                    "subset_id": row.get("subset_id"),
                    "original_sample_id": row.get("original_sample_id"),
                    "source": row.get("source"),
                    "stress_type": row.get("stress_type"),
                    "image_id": row.get("image_id"),
                    "image_path": row.get("image_path"),
                    "model_alias": model_alias,
                    "adapter_type": adapter_type,
                    "condition": condition,
                    "caption_text": caption,
                    "caption_type": condition,
                    "prompt_version": prompt_version,
                    "prompt_text": text,
                    "prompt_hash": prompt_hash(text),
                    "missing": False,
                    "metadata": row.get("metadata") or {},
                }
            )
    return inputs, missing_preserve


def validate_subset_behavior_alignment(records: list[dict[str, Any]], behavior_rows: list[dict[str, Any]], require_behavior: bool = True) -> None:
    subset_ids = {str(row.get("subset_id")) for row in records if row.get("subset_id")}
    behavior_ids = {str(row.get("subset_id")) for row in behavior_rows if row.get("subset_id")}
    missing = sorted(subset_ids - behavior_ids)
    if require_behavior and missing:
        preview = ", ".join(missing[:10])
        raise ValueError(f"E1 behavior rows missing subset_ids from fixed subset: {preview}")


def create_behavior_pair_labels(behavior_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in behavior_rows:
        condition = row.get("condition_name")
        if condition in {"positive_vs_stress_original", "positive_vs_stress_swapped"}:
            by_id[str(row["subset_id"])][str(condition)] = row
    labels: list[dict[str, Any]] = []
    for subset_id, condition_rows in sorted(by_id.items()):
        original = condition_rows.get("positive_vs_stress_original")
        swapped = condition_rows.get("positive_vs_stress_swapped")
        original_correct = bool(original and original.get("is_correct") is True)
        swapped_correct = bool(swapped and swapped.get("is_correct") is True)
        strict = original_correct and swapped_correct
        one_side = (original_correct + swapped_correct) == 1
        both_wrong = not original_correct and not swapped_correct
        if strict:
            group = "strict_correct"
        elif one_side:
            group = "one_side_correct"
        else:
            group = "both_wrong"
        original_pred = original.get("predicted_semantic_label") if original else None
        swapped_pred = swapped.get("predicted_semantic_label") if swapped else None
        invalid_count = sum(
            1
            for row in (original, swapped)
            if row is None or row.get("parse_status") not in {None, "", "valid"}
        )
        labels.append(
            {
                "subset_id": subset_id,
                "original_correct": original_correct,
                "swapped_correct": swapped_correct,
                "strict_swap_robust_correct": strict,
                "one_side_correct": one_side,
                "both_wrong": both_wrong,
                "avg_pair_correct": (float(original_correct) + float(swapped_correct)) / 2.0,
                "swap_consistent": None if original_pred is None or swapped_pred is None else original_pred == swapped_pred,
                "behavior_group": group,
                "original_parse_status": original.get("parse_status") if original else "missing",
                "swapped_parse_status": swapped.get("parse_status") if swapped else "missing",
                "invalid_count": invalid_count,
            }
        )
    return labels


def parse_layers(value: Any) -> list[int] | None:
    if value in (None, "all"):
        return None
    if isinstance(value, int):
        return [value]
    if isinstance(value, str):
        return [int(part.strip()) for part in value.split(",") if part.strip()]
    return [int(item) for item in value]


def pool_hidden_array(array: np.ndarray, method: str) -> np.ndarray:
    if array.ndim == 1:
        return array.astype(np.float32, copy=False)
    if method == "last_token":
        return array[-1].astype(np.float32, copy=False)
    if method in {"mean_all_tokens", "mean_text_tokens"}:
        # The current generic model wrapper does not expose image/text token
        # spans, so mean_text_tokens falls back to the same deterministic pooled
        # representation as mean_all_tokens. The metadata keeps the requested
        # pooling label for downstream compatibility.
        return array.mean(axis=0).astype(np.float32, copy=False)
    raise ValueError(f"Unknown pooling method: {method}")


def pooled_rows_from_states(input_row: dict[str, Any], states: Any, pooling_methods: list[str]) -> tuple[list[np.ndarray], list[dict[str, Any]], list[dict[str, Any]]]:
    vectors: list[np.ndarray] = []
    metadata_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for layer_id in states.layer_indices:
        array = states.get_layer(layer_id)
        no_nan = not bool(np.isnan(array).any())
        no_inf = not bool(np.isinf(array).any())
        for pooling in pooling_methods:
            vector = pool_hidden_array(array, pooling)
            vectors.append(vector)
            metadata_rows.append(
                {
                    "subset_id": input_row["subset_id"],
                    "original_sample_id": input_row.get("original_sample_id"),
                    "source": input_row.get("source"),
                    "stress_type": input_row.get("stress_type"),
                    "condition": input_row.get("condition"),
                    "layer_id": int(layer_id),
                    "pooling_method": pooling,
                    "vector_dim": int(vector.shape[-1]),
                    "caption_type": input_row.get("caption_type"),
                    "model_alias": input_row.get("model_alias"),
                    "adapter_type": input_row.get("adapter_type"),
                    "image_id": input_row.get("image_id"),
                    "image_path": input_row.get("image_path"),
                    "prompt_version": input_row.get("prompt_version"),
                    "prompt_hash": input_row.get("prompt_hash"),
                    "hidden_shape": "x".join(str(dim) for dim in array.shape),
                    "dtype": str(array.dtype),
                    "device": "cpu_numpy",
                    "no_nan": no_nan,
                    "no_inf": no_inf,
                }
            )
            summary_rows.append(
                {
                    "subset_id": input_row["subset_id"],
                    "condition": input_row.get("condition"),
                    "layer_id": int(layer_id),
                    "pooling_method": pooling,
                    "activation_norm": float(np.linalg.norm(vector)),
                    "hidden_shape": "x".join(str(dim) for dim in array.shape),
                    "dtype": str(array.dtype),
                    "no_nan": no_nan,
                    "no_inf": no_inf,
                }
            )
    return vectors, metadata_rows, summary_rows


def extract_latent_vectors(
    records: list[dict[str, Any]],
    model: Any,
    config: dict[str, Any],
    output_dir: Path,
    args: argparse.Namespace,
) -> LatentExtractionResult:
    extraction_cfg = config.get("latent_extraction", {}) or {}
    pooling_methods = list(extraction_cfg.get("token_pooling", ["mean_text_tokens"]))
    layer_indices = parse_layers(extraction_cfg.get("layers", "all"))
    inputs, missing_preserve = construct_latent_inputs(records, config)
    runnable_inputs = [row for row in inputs if not row.get("missing")]
    metadata_rows: list[dict[str, Any]] = []
    layer_summary_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []
    nan_count = 0
    inf_count = 0

    if args.dry_run:
        return LatentExtractionResult(
            output_dir / "latent_vectors" / "pooled_vectors.npy",
            [],
            [],
            [],
            missing_preserve_count=missing_preserve,
            pooling_methods=pooling_methods,
        )

    vectors_path = output_dir / "latent_vectors" / "pooled_vectors.npy"
    vectors_path.parent.mkdir(parents=True, exist_ok=True)
    vector_store: np.memmap | None = None
    vector_dim: int | None = None
    row_index = 0

    for input_row in tqdm(runnable_inputs, desc="E2 latent extraction", unit="condition", disable=not progress_enabled(args)):
        try:
            image = load_image(input_row["image_path"])
            states = model.extract_hidden_states(image, str(input_row["prompt_text"]), layer_indices=layer_indices)
            row_vectors, row_metadata, row_summaries = pooled_rows_from_states(input_row, states, pooling_methods)
            if row_vectors and vector_store is None:
                vector_dim = int(row_vectors[0].shape[-1])
                max_rows = len(runnable_inputs) * len(row_vectors)
                vector_store = np.lib.format.open_memmap(
                    vectors_path,
                    mode="w+",
                    dtype=np.float32,
                    shape=(max_rows, vector_dim),
                )
            if vector_store is None:
                continue
            for vector, metadata in zip(row_vectors, row_metadata, strict=True):
                if int(vector.shape[-1]) != vector_dim:
                    raise ValueError(
                        f"{input_row.get('subset_id')} layer vector dim changed from {vector_dim} to {vector.shape[-1]}"
                    )
                vector_store[row_index] = vector
                metadata["row_index"] = row_index
                metadata_rows.append(metadata)
                row_index += 1
            layer_summary_rows.extend(row_summaries)
            nan_count += sum(1 for row in row_metadata if not row["no_nan"])
            inf_count += sum(1 for row in row_metadata if not row["no_inf"])
        except Exception as exc:
            failure_rows.append(
                {
                    "subset_id": input_row.get("subset_id"),
                    "condition": input_row.get("condition"),
                    "image_path": input_row.get("image_path"),
                    "error": str(exc),
                }
            )

    if vector_store is not None:
        vector_store.flush()
    else:
        np.save(vectors_path, np.zeros((0, 0), dtype=np.float32))
    layers = sorted({int(row["layer_id"]) for row in metadata_rows})
    return LatentExtractionResult(
        vectors_path=vectors_path,
        metadata_rows=metadata_rows,
        layer_summary_rows=layer_summary_rows,
        failure_rows=failure_rows,
        nan_count=nan_count,
        inf_count=inf_count,
        missing_preserve_count=missing_preserve,
        layers=layers,
        pooling_methods=pooling_methods,
        vector_dim=vector_dim,
    )


def load_existing_vectors(output_dir: Path) -> tuple[np.ndarray, list[dict[str, Any]]]:
    paths = output_paths(output_dir, write_plots=False, write_latex=False)
    vectors = np.load(paths["pooled_vectors"], mmap_mode="r")
    metadata = load_jsonl(paths["pooled_vectors_metadata"])
    return vectors, metadata


def write_extraction_outputs(result: LatentExtractionResult, output_dir: Path) -> None:
    paths = output_paths(output_dir, write_plots=False, write_latex=False)
    write_jsonl(paths["pooled_vectors_metadata"], result.metadata_rows)
    write_csv(paths["latent_layer_summaries"], result.layer_summary_rows)
    write_jsonl(paths["latent_failures"], result.failure_rows)


def vector_lookup(vectors: np.ndarray, metadata_rows: list[dict[str, Any]]) -> dict[tuple[str, str, int, str], np.ndarray]:
    lookup: dict[tuple[str, str, int, str], np.ndarray] = {}
    for row in metadata_rows:
        key = (str(row["subset_id"]), str(row["pooling_method"]), int(row["layer_id"]), str(row["condition"]))
        lookup[key] = np.asarray(vectors[int(row["row_index"])], dtype=np.float32)
    return lookup


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 1.0
    return float(1.0 - np.dot(a, b) / denom)


def l2_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def effective_rank(matrix: np.ndarray) -> float:
    if matrix.shape[0] < 2 or not np.isfinite(matrix).all():
        return 1.0
    centered = matrix - matrix.mean(axis=0, keepdims=True)
    _, singular_values, _ = np.linalg.svd(centered, full_matrices=False)
    eigenvalues = singular_values**2
    total = float(np.sum(eigenvalues))
    if total <= 0:
        return 1.0
    probs = eigenvalues / total
    probs = probs[probs > 0]
    entropy = -float(np.sum(probs * np.log(probs)))
    return float(np.exp(entropy))


def compression_row(matrix: np.ndarray) -> dict[str, Any]:
    if matrix.shape[0] < 2 or not np.isfinite(matrix).all():
        return {
            "pc1_variance_ratio": 1.0,
            "participation_ratio": 1.0,
            "effective_rank": 1.0,
            "k90": 1,
        }
    centered = matrix - matrix.mean(axis=0, keepdims=True)
    if not np.any(centered != 0):
        return {
            "pc1_variance_ratio": 1.0,
            "participation_ratio": 1.0,
            "effective_rank": 1.0,
            "k90": 1,
        }
    singular_values = np.linalg.svd(centered, full_matrices=False, compute_uv=False)
    eigenvalues = singular_values**2
    eigenvalues = eigenvalues[eigenvalues > 0]
    total = float(np.sum(eigenvalues))
    if total <= 0 or not np.isfinite(total):
        return {
            "pc1_variance_ratio": 1.0,
            "participation_ratio": 1.0,
            "effective_rank": 1.0,
            "k90": 1,
        }
    ratios = eigenvalues / total
    cumulative = np.cumsum(ratios)
    k90_indices = np.where(cumulative >= 0.9)[0]
    k90 = int(k90_indices[0]) + 1 if len(k90_indices) else len(ratios)
    participation = float(total**2 / np.sum(eigenvalues**2))
    probs = ratios[ratios > 0]
    eff_rank = float(np.exp(-np.sum(probs * np.log(probs))))
    return {
        "pc1_variance_ratio": float(ratios[0]),
        "participation_ratio": participation,
        "effective_rank": eff_rank,
        "k90": k90,
    }


def compute_latent_metric_rows(vectors: np.ndarray, metadata_rows: list[dict[str, Any]], *, progress_disable: bool = True) -> list[dict[str, Any]]:
    groups: dict[tuple[str, int, str, str, str, str], list[int]] = defaultdict(list)
    for row in metadata_rows:
        scopes = [("overall", "", "")]
        scopes.append(("source", str(row.get("source") or ""), ""))
        scopes.append(("stress_type", "", str(row.get("stress_type") or "")))
        for scope, source, stress_type in scopes:
            groups[(scope, int(row["layer_id"]), str(row["condition"]), str(row["pooling_method"]), source, stress_type)].append(int(row["row_index"]))
    rows: list[dict[str, Any]] = []
    for (scope, layer_id, condition, pooling, source, stress_type), indices in tqdm(
        sorted(groups.items()),
        desc="E2 compression metrics",
        unit="group",
        disable=progress_disable,
    ):
        matrix = np.asarray(vectors[indices], dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1)
        row = {
            "scope": scope,
            "source": source,
            "stress_type": stress_type,
            "layer_id": layer_id,
            "condition": condition,
            "pooling_method": pooling,
            "n_vectors": len(indices),
            "mean_activation_norm": float(np.mean(norms)) if len(norms) else None,
            "std_activation_norm": float(np.std(norms)) if len(norms) else None,
            "min_activation_norm": float(np.min(norms)) if len(norms) else None,
            "max_activation_norm": float(np.max(norms)) if len(norms) else None,
        }
        row.update(compression_row(matrix))
        rows.append(row)
    return rows


def compute_pairwise_distances(vectors: np.ndarray, metadata_rows: list[dict[str, Any]], *, progress_disable: bool = True) -> list[dict[str, Any]]:
    lookup = vector_lookup(vectors, metadata_rows)
    meta_by_id = {str(row["subset_id"]): row for row in metadata_rows}
    keys = sorted({(str(row["subset_id"]), str(row["pooling_method"]), int(row["layer_id"])) for row in metadata_rows})
    rows: list[dict[str, Any]] = []
    for subset_id, pooling, layer_id in tqdm(
        keys,
        desc="E2 pairwise distances",
        unit="triple",
        disable=progress_disable,
    ):
        positive = lookup.get((subset_id, pooling, layer_id, "positive"))
        preserve = lookup.get((subset_id, pooling, layer_id, "preserve"))
        stress = lookup.get((subset_id, pooling, layer_id, "stress"))
        if positive is None or stress is None:
            continue
        meta = meta_by_id[subset_id]
        row = {
            "subset_id": subset_id,
            "source": meta.get("source"),
            "stress_type": meta.get("stress_type"),
            "pooling_method": pooling,
            "layer_id": layer_id,
            "cosine_distance_positive_preserve": None if preserve is None else cosine_distance(positive, preserve),
            "cosine_distance_positive_stress": cosine_distance(positive, stress),
            "cosine_distance_preserve_stress": None if preserve is None else cosine_distance(preserve, stress),
            "l2_distance_positive_preserve": None if preserve is None else l2_distance(positive, preserve),
            "l2_distance_positive_stress": l2_distance(positive, stress),
            "l2_distance_preserve_stress": None if preserve is None else l2_distance(preserve, stress),
        }
        rows.append(row)
    return rows


def mean(values: Iterable[Any]) -> float | None:
    clean = [float(value) for value in values if value not in (None, "") and math.isfinite(float(value))]
    return float(np.mean(clean)) if clean else None


def compute_stress_preserve_gaps(metric_rows: list[dict[str, Any]], pairwise_rows: list[dict[str, Any]], preferred_pooling: str, *, progress_disable: bool = True) -> list[dict[str, Any]]:
    by_key_condition: dict[tuple[str, str, str, int, str], dict[str, Any]] = {}
    for row in metric_rows:
        if row.get("pooling_method") == preferred_pooling:
            key = (str(row.get("scope")), str(row.get("source") or ""), str(row.get("stress_type") or ""), int(row["layer_id"]), str(row["condition"]))
            by_key_condition[key] = row
    pairwise_groups: dict[tuple[str, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in pairwise_rows:
        if row.get("pooling_method") != preferred_pooling:
            continue
        pairwise_groups[("overall", "", "", int(row["layer_id"]))].append(row)
        pairwise_groups[("source", str(row.get("source") or ""), "", int(row["layer_id"]))].append(row)
        pairwise_groups[("stress_type", "", str(row.get("stress_type") or ""), int(row["layer_id"]))].append(row)
    rows: list[dict[str, Any]] = []
    base_keys = sorted({key[:-1] for key in by_key_condition})
    for scope, source, stress_type, layer_id in tqdm(
        base_keys,
        desc="E2 stress-preserve gaps",
        unit="layer",
        disable=progress_disable,
    ):
        stress = by_key_condition.get((scope, source, stress_type, layer_id, "stress"))
        preserve = by_key_condition.get((scope, source, stress_type, layer_id, "preserve"))
        if not stress or not preserve:
            continue
        distances = pairwise_groups.get((scope, source, stress_type, layer_id), [])
        mean_ps = mean(row.get("cosine_distance_positive_stress") for row in distances)
        mean_pp = mean(row.get("cosine_distance_positive_preserve") for row in distances)
        rows.append(
            {
                "scope": scope,
                "source": source,
                "stress_type": stress_type,
                "layer_id": layer_id,
                "pooling_method": preferred_pooling,
                "pc1_gap_stress_minus_preserve": stress.get("pc1_variance_ratio") - preserve.get("pc1_variance_ratio"),
                "participation_ratio_drop_stress_minus_preserve": preserve.get("participation_ratio") - stress.get("participation_ratio"),
                "effective_rank_drop_stress_minus_preserve": preserve.get("effective_rank") - stress.get("effective_rank"),
                "k90_drop_stress_minus_preserve": preserve.get("k90") - stress.get("k90"),
                "mean_cosine_distance_positive_stress": mean_ps,
                "mean_cosine_distance_positive_preserve": mean_pp,
                "mean_distance_gap": None if mean_ps is None or mean_pp is None else mean_ps - mean_pp,
            }
        )
    return rows


def compute_crash_layers(gap_rows: list[dict[str, Any]], *, progress_disable: bool = True) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in gap_rows:
        groups[(str(row["scope"]), str(row.get("source") or ""), str(row.get("stress_type") or ""), str(row.get("pooling_method")))].append(row)
    rows: list[dict[str, Any]] = []
    for (scope, source, stress_type, pooling), group in tqdm(
        sorted(groups.items()),
        desc="E2 crash layers",
        unit="group",
        disable=progress_disable,
    ):
        sorted_group = sorted(group, key=lambda row: int(row["layer_id"]))
        metric_name = "pc1_gap_stress_minus_preserve"
        if all(row.get(metric_name) in (None, "") for row in sorted_group):
            metric_name = "mean_distance_gap"
        best = max(sorted_group, key=lambda row: float(row.get(metric_name) or -math.inf))
        first_layer = int(sorted_group[0]["layer_id"])
        last_layer = int(sorted_group[-1]["layer_id"])
        crash_layer = int(best["layer_id"])
        rows.append(
            {
                "scope": scope,
                "source": source,
                "stress_type": stress_type,
                "pooling_method": pooling,
                "crash_layer": crash_layer,
                "crash_magnitude": best.get(metric_name),
                "crash_metric_name": metric_name,
                "crash_metric_value": best.get(metric_name),
                "is_first_layer": crash_layer == first_layer,
                "is_last_layer": crash_layer == last_layer,
            }
        )
    return rows


def join_sample_instability(
    pairwise_rows: list[dict[str, Any]],
    gap_rows: list[dict[str, Any]],
    crash_rows: list[dict[str, Any]],
    pair_labels: list[dict[str, Any]],
    preferred_pooling: str,
    *,
    progress_disable: bool = True,
) -> list[dict[str, Any]]:
    labels = {row["subset_id"]: row for row in pair_labels}
    overall_gaps = [row for row in gap_rows if row.get("scope") == "overall" and row.get("pooling_method") == preferred_pooling]
    max_pc1_gap = max((float(row.get("pc1_gap_stress_minus_preserve") or 0.0) for row in overall_gaps), default=None)
    max_rank_drop = max((float(row.get("participation_ratio_drop_stress_minus_preserve") or 0.0) for row in overall_gaps), default=None)
    max_effective_rank_drop = max((float(row.get("effective_rank_drop_stress_minus_preserve") or 0.0) for row in overall_gaps), default=None)
    crash = next((row for row in crash_rows if row.get("scope") == "overall" and row.get("pooling_method") == preferred_pooling), {})
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in pairwise_rows:
        if row.get("pooling_method") == preferred_pooling:
            groups[str(row["subset_id"])].append(row)
    joined: list[dict[str, Any]] = []
    for subset_id, rows in tqdm(
        sorted(groups.items()),
        desc="E2 behavior-latent join",
        unit="sample",
        disable=progress_disable,
    ):
        label = labels.get(subset_id)
        if not label:
            continue
        gaps = [
            float(row["cosine_distance_positive_stress"]) - float(row["cosine_distance_positive_preserve"])
            for row in rows
            if row.get("cosine_distance_positive_stress") is not None and row.get("cosine_distance_positive_preserve") is not None
        ]
        joined.append(
            {
                "subset_id": subset_id,
                "source": rows[0].get("source"),
                "stress_type": rows[0].get("stress_type"),
                "behavior_group": label.get("behavior_group"),
                "avg_pair_correct": label.get("avg_pair_correct"),
                "strict_swap_robust_correct": label.get("strict_swap_robust_correct"),
                "one_side_correct": label.get("one_side_correct"),
                "both_wrong": label.get("both_wrong"),
                "max_layer_distance_gap": max(gaps) if gaps else None,
                "mean_layer_distance_gap": mean(gaps),
                "crash_magnitude": crash.get("crash_magnitude"),
                "crash_layer": crash.get("crash_layer"),
                "max_pc1_gap": max_pc1_gap,
                "max_rank_drop": max_rank_drop,
                "max_effective_rank_drop": max_effective_rank_drop,
            }
        )
    return joined


def safe_pearson(x: list[float], y: list[float]) -> float | None:
    if len(x) < 2 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return float(np.corrcoef(np.asarray(x), np.asarray(y))[0, 1])


def rankdata(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda idx: values[idx])
    ranks = [0.0] * len(values)
    idx = 0
    while idx < len(order):
        j = idx
        while j + 1 < len(order) and values[order[j + 1]] == values[order[idx]]:
            j += 1
        rank = (idx + j + 2) / 2.0
        for k in range(idx, j + 1):
            ranks[order[k]] = rank
        idx = j + 1
    return ranks


def safe_spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 2:
        return None
    return safe_pearson(rankdata(x), rankdata(y))


def correlation_analysis(joined_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    metrics = ["max_layer_distance_gap", "crash_magnitude", "max_pc1_gap", "max_rank_drop", "max_effective_rank_drop"]
    rows: list[dict[str, Any]] = []
    for metric in metrics:
        pairs = [
            (float(row["avg_pair_correct"]), float(row[metric]))
            for row in joined_rows
            if row.get("avg_pair_correct") is not None and row.get(metric) is not None
        ]
        x = [pair[0] for pair in pairs]
        y = [pair[1] for pair in pairs]
        rows.append(
            {
                "metric": metric,
                "n": len(pairs),
                "pearson": safe_pearson(x, y),
                "spearman": safe_spearman(x, y),
            }
        )
    return rows


def group_summary(rows: list[dict[str, Any]], group_key: str) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get(group_key) or "")].append(row)
    output: list[dict[str, Any]] = []
    for group, subset in sorted(groups.items()):
        output.append(
            {
                group_key: group,
                "n_samples": len(subset),
                "mean_crash_magnitude": mean(row.get("crash_magnitude") for row in subset),
                "mean_max_layer_distance_gap": mean(row.get("max_layer_distance_gap") for row in subset),
                "mean_max_pc1_gap": mean(row.get("max_pc1_gap") for row in subset),
                "mean_max_rank_drop": mean(row.get("max_rank_drop") for row in subset),
                "mean_effective_rank_drop": mean(row.get("max_effective_rank_drop") for row in subset),
                "strict_correct_count": sum(1 for row in subset if row.get("strict_swap_robust_correct") is True),
                "one_side_correct_count": sum(1 for row in subset if row.get("one_side_correct") is True),
                "both_wrong_count": sum(1 for row in subset if row.get("both_wrong") is True),
            }
        )
    return output


def bootstrap_ci(values: list[float], seed: int, samples: int) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    rng = random.Random(seed)
    means = []
    for _ in range(samples):
        draw = [values[rng.randrange(len(values))] for _ in values]
        means.append(float(np.mean(draw)))
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def compute_correct_only_instability(
    vectors: np.ndarray,
    metadata_rows: list[dict[str, Any]],
    pairwise_rows: list[dict[str, Any]],
    pair_labels: list[dict[str, Any]],
    preferred_pooling: str,
    config: dict[str, Any],
    *,
    progress_disable: bool = True,
) -> list[dict[str, Any]]:
    strict_ids = {row["subset_id"] for row in pair_labels if row.get("strict_swap_robust_correct") is True}
    if not strict_ids:
        return []
    strict_meta = [row for row in metadata_rows if row.get("subset_id") in strict_ids and row.get("pooling_method") == preferred_pooling]
    strict_vectors = vectors[[int(row["row_index"]) for row in strict_meta]] if strict_meta else np.zeros((0, 0), dtype=np.float32)
    local_rows = compute_latent_metric_rows(
        strict_vectors,
        [{**row, "row_index": index} for index, row in enumerate(strict_meta)],
        progress_disable=progress_disable,
    )
    metric_by_key = {(int(row["layer_id"]), row["condition"]): row for row in local_rows if row.get("scope") == "overall"}
    distances_by_layer: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in pairwise_rows:
        if row.get("subset_id") in strict_ids and row.get("pooling_method") == preferred_pooling:
            distances_by_layer[int(row["layer_id"])].append(row)
    bootstrap_enabled = as_bool(config.get("analysis", {}).get("bootstrap_ci", True))
    bootstrap_samples = int(config.get("analysis", {}).get("bootstrap_samples", 1000))
    rows: list[dict[str, Any]] = []
    for layer_id in tqdm(
        sorted({key[0] for key in metric_by_key}),
        desc="E2 correct-only",
        unit="layer",
        disable=progress_disable,
    ):
        stress = metric_by_key.get((layer_id, "stress"), {})
        preserve = metric_by_key.get((layer_id, "preserve"), {})
        distances = distances_by_layer.get(layer_id, [])
        gap_values = [
            float(row["cosine_distance_positive_stress"]) - float(row["cosine_distance_positive_preserve"])
            for row in distances
            if row.get("cosine_distance_positive_preserve") is not None
        ]
        ci_low, ci_high = bootstrap_ci(gap_values, int(config.get("seed", 42)) + layer_id, bootstrap_samples) if bootstrap_enabled else (None, None)
        rows.append(
            {
                "subset_group": "strict_correct",
                "layer_id": layer_id,
                "pooling_method": preferred_pooling,
                "n_samples": len(strict_ids),
                "mean_cosine_distance_positive_preserve": mean(row.get("cosine_distance_positive_preserve") for row in distances),
                "mean_cosine_distance_positive_stress": mean(row.get("cosine_distance_positive_stress") for row in distances),
                "mean_distance_gap": mean(gap_values),
                "mean_distance_gap_ci_low": ci_low,
                "mean_distance_gap_ci_high": ci_high,
                "stress_pc1": stress.get("pc1_variance_ratio"),
                "preserve_pc1": preserve.get("pc1_variance_ratio"),
                "pc1_gap": None if not stress or not preserve else stress.get("pc1_variance_ratio") - preserve.get("pc1_variance_ratio"),
                "stress_participation_ratio": stress.get("participation_ratio"),
                "preserve_participation_ratio": preserve.get("participation_ratio"),
                "participation_ratio_drop": None if not stress or not preserve else preserve.get("participation_ratio") - stress.get("participation_ratio"),
                "stress_effective_rank": stress.get("effective_rank"),
                "preserve_effective_rank": preserve.get("effective_rank"),
                "effective_rank_drop": None if not stress or not preserve else preserve.get("effective_rank") - stress.get("effective_rank"),
                "stress_k90": stress.get("k90"),
                "preserve_k90": preserve.get("k90"),
                "k90_drop": None if not stress or not preserve else preserve.get("k90") - stress.get("k90"),
            }
        )
    return rows


def run_analyses(
    vectors: np.ndarray,
    metadata_rows: list[dict[str, Any]],
    pair_labels: list[dict[str, Any]],
    config: dict[str, Any],
    *,
    progress_disable: bool = True,
) -> E2Outputs:
    preferred_pooling = str(config.get("latent_extraction", {}).get("preferred_pooling", "mean_text_tokens"))
    latent_metric_rows = compute_latent_metric_rows(vectors, metadata_rows, progress_disable=progress_disable)
    pairwise_rows = compute_pairwise_distances(vectors, metadata_rows, progress_disable=progress_disable)
    gap_rows = compute_stress_preserve_gaps(latent_metric_rows, pairwise_rows, preferred_pooling, progress_disable=progress_disable)
    crash_rows = compute_crash_layers(gap_rows, progress_disable=progress_disable)
    joined_rows = join_sample_instability(pairwise_rows, gap_rows, crash_rows, pair_labels, preferred_pooling, progress_disable=progress_disable)
    correct_only_rows = compute_correct_only_instability(
        vectors,
        metadata_rows,
        pairwise_rows,
        pair_labels,
        preferred_pooling,
        config,
        progress_disable=progress_disable,
    )
    behavior_group_rows = group_summary(joined_rows, "behavior_group")
    source_rows = group_summary(joined_rows, "source")
    stress_type_rows = group_summary(joined_rows, "stress_type")
    correlation_rows = correlation_analysis(joined_rows)
    warnings: list[str] = []
    if crash_rows:
        if all(row.get("is_first_layer") for row in crash_rows):
            warnings.append("crash layer is always the first layer")
        if all(row.get("is_last_layer") for row in crash_rows):
            warnings.append("crash layer is always the last layer")
    return E2Outputs(
        pair_labels=pair_labels,
        latent_metric_rows=latent_metric_rows,
        pairwise_rows=pairwise_rows,
        gap_rows=gap_rows,
        crash_rows=crash_rows,
        joined_rows=joined_rows,
        correct_only_rows=correct_only_rows,
        behavior_group_rows=behavior_group_rows,
        source_rows=source_rows,
        stress_type_rows=stress_type_rows,
        correlation_rows=correlation_rows,
        warnings=warnings,
    )


def write_latex_table(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    def esc(value: Any) -> str:
        text = "" if value is None else str(value)
        return text.replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("%", "\\%")

    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["\\begin{tabular}{" + "l" * len(columns) + "}", "\\toprule", " & ".join(esc(col) for col in columns) + " \\\\", "\\midrule"]
    for row in rows:
        lines.append(" & ".join(esc(row.get(col, "")) for col in columns) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_plots(output_dir: Path, outputs: E2Outputs, preferred_pooling: str) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return

    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    metric_rows = [row for row in outputs.latent_metric_rows if row.get("scope") == "overall" and row.get("pooling_method") == preferred_pooling]
    for metric, filename, ylabel in [
        ("pc1_variance_ratio", "layerwise_pc1.png", "PC1 variance ratio"),
        ("participation_ratio", "layerwise_pr.png", "Participation ratio"),
        ("effective_rank", "layerwise_effective_rank.png", "Effective rank"),
    ]:
        plt.figure(figsize=(7, 4))
        for condition in ["preserve", "stress"]:
            rows = sorted([row for row in metric_rows if row.get("condition") == condition], key=lambda row: int(row["layer_id"]))
            if rows:
                plt.plot([row["layer_id"] for row in rows], [row.get(metric) for row in rows], label=condition)
        plt.xlabel("Layer")
        plt.ylabel(ylabel)
        plt.legend()
        plt.tight_layout()
        plt.savefig(plot_dir / filename, dpi=160)
        plt.close()

    gaps = sorted([row for row in outputs.gap_rows if row.get("scope") == "overall" and row.get("pooling_method") == preferred_pooling], key=lambda row: int(row["layer_id"]))
    if gaps:
        plt.figure(figsize=(7, 4))
        plt.plot([row["layer_id"] for row in gaps], [row.get("mean_distance_gap") for row in gaps])
        plt.xlabel("Layer")
        plt.ylabel("Mean distance gap")
        plt.tight_layout()
        plt.savefig(plot_dir / "layerwise_distance_gap.png", dpi=160)
        plt.close()

    if outputs.correct_only_rows:
        rows = sorted(outputs.correct_only_rows, key=lambda row: int(row["layer_id"]))
        plt.figure(figsize=(7, 4))
        plt.plot([row["layer_id"] for row in rows], [row.get("mean_distance_gap") for row in rows])
        plt.xlabel("Layer")
        plt.ylabel("Strict-correct distance gap")
        plt.tight_layout()
        plt.savefig(plot_dir / "correct_only_instability.png", dpi=160)
        plt.close()

    if outputs.behavior_group_rows:
        plt.figure(figsize=(7, 4))
        plt.bar([row["behavior_group"] for row in outputs.behavior_group_rows], [row.get("mean_max_layer_distance_gap") or 0.0 for row in outputs.behavior_group_rows])
        plt.ylabel("Mean max layer distance gap")
        plt.tight_layout()
        plt.savefig(plot_dir / "behavior_group_instability.png", dpi=160)
        plt.close()


def write_e2_outputs(output_dir: Path, outputs: E2Outputs, extraction: LatentExtractionResult, config: dict[str, Any]) -> None:
    paths = output_paths(
        output_dir,
        write_plots=as_bool(config.get("reports", {}).get("write_plots", True)),
        write_latex=as_bool(config.get("reports", {}).get("write_latex_tables", True)),
    )
    write_csv(paths["behavior_pair_labels"], outputs.pair_labels, PAIR_LABEL_FIELDS)
    write_csv(paths["latent_metric_by_layer_condition"], outputs.latent_metric_rows)
    write_csv(paths["latent_pairwise_distances"], outputs.pairwise_rows)
    write_csv(paths["stress_preserve_gaps"], outputs.gap_rows)
    write_csv(paths["crash_layer_summary"], outputs.crash_rows)
    write_csv(paths["behavior_latent_joined"], outputs.joined_rows)
    write_csv(paths["correct_only_instability"], outputs.correct_only_rows)
    write_csv(paths["behavior_group_comparison"], outputs.behavior_group_rows)
    write_csv(paths["source_breakdown"], outputs.source_rows)
    write_csv(paths["stress_type_breakdown"], outputs.stress_type_rows)
    write_csv(paths["correlation_analysis"], outputs.correlation_rows)
    if as_bool(config.get("reports", {}).get("write_plots", True)):
        write_plots(output_dir, outputs, str(config.get("latent_extraction", {}).get("preferred_pooling", "mean_text_tokens")))
    if as_bool(config.get("reports", {}).get("write_latex_tables", True)):
        write_latex_table(paths["latex_correct_only"], outputs.correct_only_rows, ["layer_id", "mean_distance_gap", "stress_pc1", "preserve_pc1", "pc1_gap"])
        write_latex_table(paths["latex_behavior_group"], outputs.behavior_group_rows, ["behavior_group", "n_samples", "mean_max_layer_distance_gap", "mean_crash_magnitude"])
        write_latex_table(paths["latex_stress_type"], outputs.stress_type_rows, ["stress_type", "n_samples", "mean_max_layer_distance_gap", "strict_correct_count"])
    write_report(paths["report"], outputs, extraction, config)


def behavior_recap(pair_labels: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(pair_labels)
    strict = sum(1 for row in pair_labels if row.get("strict_swap_robust_correct") is True)
    invalid = sum(int(row.get("invalid_count") or 0) for row in pair_labels)
    avg_pair = mean(row.get("avg_pair_correct") for row in pair_labels)
    return {
        "n": n,
        "strict_count": strict,
        "one_side_count": sum(1 for row in pair_labels if row.get("one_side_correct") is True),
        "both_wrong_count": sum(1 for row in pair_labels if row.get("both_wrong") is True),
        "avg_pair_accuracy": avg_pair,
        "strict_swap_robust_accuracy": strict / n if n else None,
        "invalid_rate": invalid / (2 * n) if n else None,
    }


def write_report(path: Path, outputs: E2Outputs, extraction: LatentExtractionResult, config: dict[str, Any]) -> None:
    recap = behavior_recap(outputs.pair_labels)
    crash = next((row for row in outputs.crash_rows if row.get("scope") == "overall"), {})
    correct_peak = max(outputs.correct_only_rows, key=lambda row: float(row.get("mean_distance_gap") or -math.inf), default={})
    warnings = list(outputs.warnings)
    if extraction.failure_rows:
        warnings.append(f"latent extraction failures: {len(extraction.failure_rows)}")
    if extraction.missing_preserve_count:
        warnings.append(f"missing preserve captions: {extraction.missing_preserve_count}")
    lines = [
        "# E2 Behavior-Latent Decoupling Report",
        "",
        "## Overview",
        "",
        f"- model_alias: `{config.get('model', {}).get('model_alias')}`",
        f"- subset path: `{config.get('subset_path')}`",
        f"- E1 behavior path: `{config.get('e1_behavior_path')}`",
        f"- output directory: `{config.get('output_dir')}`",
        f"- samples: `{recap['n']}`",
        f"- strict_correct / one_side_correct / both_wrong: `{recap['strict_count']}` / `{recap['one_side_count']}` / `{recap['both_wrong_count']}`",
        "",
        "## E1 Behavior Recap",
        "",
        f"- avg_pair_accuracy: `{recap['avg_pair_accuracy']}`",
        f"- strict_swap_robust_accuracy: `{recap['strict_swap_robust_accuracy']}`",
        f"- invalid_rate: `{recap['invalid_rate']}`",
        "",
        "## Latent Extraction Status",
        "",
        f"- layers: `{len(extraction.layers)}`",
        f"- pooling methods: `{', '.join(extraction.pooling_methods)}`",
        f"- preferred pooling: `{config.get('latent_extraction', {}).get('preferred_pooling')}`",
        f"- NaN count: `{extraction.nan_count}`",
        f"- Inf count: `{extraction.inf_count}`",
        f"- missing preserve count: `{extraction.missing_preserve_count}`",
        f"- vector dim: `{extraction.vector_dim}`",
        "",
        "## All-Sample Behavior-Latent Decoupling",
        "",
        "| metric | n | pearson | spearman |",
        "| --- | --- | --- | --- |",
    ]
    for row in outputs.correlation_rows:
        lines.append(f"| {row['metric']} | {row['n']} | {row['pearson']} | {row['spearman']} |")
    lines.extend(
        [
            "",
            "## Correct-Only Instability",
            "",
            f"- peak strict-correct layer: `{correct_peak.get('layer_id')}`",
            f"- mean distance gap at peak: `{correct_peak.get('mean_distance_gap')}`",
            f"- stress PC1 at peak: `{correct_peak.get('stress_pc1')}`",
            f"- preserve PC1 at peak: `{correct_peak.get('preserve_pc1')}`",
            f"- PC1 gap at peak: `{correct_peak.get('pc1_gap')}`",
            "",
            "## Behavior-Group Comparison",
            "",
            "| group | n | mean max distance gap | mean crash magnitude |",
            "| --- | --- | --- | --- |",
        ]
    )
    for row in outputs.behavior_group_rows:
        lines.append(f"| {row.get('behavior_group')} | {row.get('n_samples')} | {row.get('mean_max_layer_distance_gap')} | {row.get('mean_crash_magnitude')} |")
    lines.extend(
        [
            "",
            "## Layerwise Structure",
            "",
            f"- crash layer: `{crash.get('crash_layer')}`",
            f"- crash magnitude: `{crash.get('crash_magnitude')}`",
            f"- crash metric: `{crash.get('crash_metric_name')}`",
            "",
            "## Warnings And Limitations",
            "",
        ]
    )
    lines.extend(f"- {warning}" for warning in warnings) if warnings else lines.append("- none")
    lines.extend(
        [
            "",
            "## Recommended Next Experiment",
            "",
            "If E2 passes, run E3 Stress Specificity / Selectivity Control. If the layerwise PC1 / PR trends are meaningful, also prepare E4 Directional Structure and E5 intervention pilots.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_metadata(config_path: Path, config: dict[str, Any], records: list[dict[str, Any]], paths: dict[str, Path], debug: bool) -> dict[str, Any]:
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit_hash(),
        "config_path": str(config_path),
        "resolved_config": config,
        "subset_path": config.get("subset_path"),
        "e1_behavior_path": config.get("e1_behavior_path"),
        "model_alias": config.get("model", {}).get("model_alias"),
        "model_name_or_path": config.get("model", {}).get("model_name_or_path"),
        "adapter_type": config.get("model", {}).get("adapter_type"),
        "seed": config.get("seed"),
        "prompt_version": config.get("latent_prompt", {}).get("prompt_version"),
        "pooling_methods": config.get("latent_extraction", {}).get("token_pooling"),
        "output_paths": {key: str(value) for key, value in paths.items()},
        "debug_mode": debug,
        "sample_count": len(records),
    }


def load_and_prepare_records(config: dict[str, Any], args: argparse.Namespace) -> list[dict[str, Any]]:
    records = load_jsonl(Path(config["subset_path"]))
    records = attach_resolved_image_paths(records, config)
    debug_max = args.debug_max_samples
    if debug_max is None and config.get("run", {}).get("debug_max_samples") is not None:
        debug_max = int(config["run"]["debug_max_samples"])
    if debug_max:
        records = deterministic_stratified_sample(records, int(debug_max), int(config.get("seed", 42)))
    for row in records:
        if not row.get("subset_id"):
            raise ValueError("subset record missing subset_id")
        if not row.get("image_path") or not Path(str(row["image_path"])).exists():
            raise ValueError(f"{row.get('subset_id')}: image_path missing or not found: {row.get('image_path')}")
    return records


def resolve_model(config: dict[str, Any], args: argparse.Namespace) -> Any:
    model_cfg = dict(config.get("model", {}) or {})
    if args.model_alias:
        model_cfg["model_alias"] = args.model_alias
    model_cfg.setdefault("adapter_type", "generative_mllm")
    if model_cfg.get("adapter_type") != "generative_mllm":
        raise ValueError("E2 latent extraction currently requires a white-box generative_mllm adapter")
    model_cfg["model_alias"] = str(model_cfg.get("model_alias") or "qwen3vl_4b")
    model_cfg["anchor_model_tag"] = canonical_model_alias(model_cfg["model_alias"])
    return resolve_generative_model(model_cfg)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--debug-max-samples", type=int)
    parser.add_argument("--skip-extraction", action="store_true")
    parser.add_argument("--skip-metrics", action="store_true")
    parser.add_argument("--skip-analysis", action="store_true")
    parser.add_argument("--model-alias")
    parser.add_argument("--e25-recommended-config", help="Apply an E2.5 recommended_e2_rerun_config.yaml snippet.")
    parser.add_argument("--no-progress", action="store_true")
    return parser.parse_args()


def print_summary(config: dict[str, Any], outputs: E2Outputs | None, extraction: LatentExtractionResult | None) -> None:
    print("E2 Behavior-Latent Decoupling completed.")
    print("")
    print("Model:")
    print(config.get("model", {}).get("model_alias", ""))
    print("")
    if outputs is not None:
        recap = behavior_recap(outputs.pair_labels)
        print("Samples:")
        print(f"- total subset_ids: {recap['n']}")
        print(f"- strict_correct: {recap['strict_count']}")
        print(f"- one_side_correct: {recap['one_side_count']}")
        print(f"- both_wrong: {recap['both_wrong_count']}")
        print("")
    if extraction is not None:
        print("Latent extraction:")
        print(f"- layers: {len(extraction.layers)}")
        print(f"- pooling methods: {', '.join(extraction.pooling_methods)}")
        print(f"- preferred pooling: {config.get('latent_extraction', {}).get('preferred_pooling')}")
        print(f"- NaN count: {extraction.nan_count}")
        print(f"- Inf count: {extraction.inf_count}")
        print(f"- missing preserve count: {extraction.missing_preserve_count}")
        print("")
    if outputs is not None:
        preferred = config.get("latent_extraction", {}).get("preferred_pooling")
        overall_gap = next((row for row in outputs.gap_rows if row.get("scope") == "overall" and row.get("pooling_method") == preferred), {})
        correct_peak = max(outputs.correct_only_rows, key=lambda row: float(row.get("mean_distance_gap") or -math.inf), default={})
        crash = next((row for row in outputs.crash_rows if row.get("scope") == "overall" and row.get("pooling_method") == preferred), {})
        print("Key E2 metrics:")
        print(f"- mean cosine distance positive-preserve: {overall_gap.get('mean_cosine_distance_positive_preserve')}")
        print(f"- mean cosine distance positive-stress: {overall_gap.get('mean_cosine_distance_positive_stress')}")
        print(f"- mean distance gap: {overall_gap.get('mean_distance_gap')}")
        print(f"- correct-only stress PC1: {correct_peak.get('stress_pc1')}")
        print(f"- correct-only preserve PC1: {correct_peak.get('preserve_pc1')}")
        print(f"- correct-only PC1 gap: {correct_peak.get('pc1_gap')}")
        print(f"- correct-only stress PR/effective rank: {correct_peak.get('stress_participation_ratio')} / {correct_peak.get('stress_effective_rank')}")
        print(f"- correct-only preserve PR/effective rank: {correct_peak.get('preserve_participation_ratio')} / {correct_peak.get('preserve_effective_rank')}")
        print(f"- correct-only rank drop: {correct_peak.get('effective_rank_drop')}")
        print(f"- crash layer: {crash.get('crash_layer')}")
        print(f"- crash magnitude: {crash.get('crash_magnitude')}")
        print("")
    print("Reports:")
    print(f"- {Path(config['output_dir']) / 'e2_behavior_latent_decoupling_report.md'}")
    print("")
    print("Recommended next step:")
    print("If E2 passes, run E3 Stress Specificity / Selectivity Control. If E2 shows strong layerwise structure, also prepare E4 Directional Structure.")


def main() -> None:
    args = parse_args()
    config_path = Path(args.config)
    config = read_config(config_path)
    if args.e25_recommended_config:
        recommendation = read_config(Path(args.e25_recommended_config))
        config = apply_e25_recommendation(config, recommendation)
    if args.model_alias:
        config.setdefault("model", {})["model_alias"] = args.model_alias
    output_dir = Path(config.get("output_dir", "outputs/s3e/e2_behavior_latent_decoupling/qwen3vl_4b"))
    config["output_dir"] = str(output_dir)
    write_plots_enabled = as_bool(config.get("reports", {}).get("write_plots", True))
    write_latex_enabled = as_bool(config.get("reports", {}).get("write_latex_tables", True))
    paths = output_paths(output_dir, write_plots_enabled, write_latex_enabled)
    overwrite = args.overwrite or as_bool(config.get("overwrite", False))
    writable_paths = dict(paths)
    if args.skip_extraction:
        for key in ("pooled_vectors", "pooled_vectors_metadata", "latent_layer_summaries", "latent_failures"):
            writable_paths.pop(key, None)
    if args.skip_metrics or args.skip_analysis:
        for key in (
            "latent_metric_by_layer_condition",
            "latent_pairwise_distances",
            "stress_preserve_gaps",
            "crash_layer_summary",
            "behavior_latent_joined",
            "correct_only_instability",
            "behavior_group_comparison",
            "source_breakdown",
            "stress_type_breakdown",
            "correlation_analysis",
            "report",
            "metadata",
            "plot_layerwise_pc1",
            "plot_layerwise_pr",
            "plot_layerwise_effective_rank",
            "plot_layerwise_distance_gap",
            "plot_correct_only",
            "plot_behavior_group",
            "latex_correct_only",
            "latex_behavior_group",
            "latex_stress_type",
        ):
            writable_paths.pop(key, None)
    ensure_writable(writable_paths, overwrite, args.dry_run)

    records = load_and_prepare_records(config, args)
    behavior_rows = load_jsonl(Path(config["e1_behavior_path"]))
    validate_subset_behavior_alignment(records, behavior_rows, as_bool(config.get("behavior_join", {}).get("require_e1_behavior", True)))
    pair_labels = create_behavior_pair_labels(behavior_rows)
    record_ids = {row["subset_id"] for row in records}
    pair_labels = [row for row in pair_labels if row["subset_id"] in record_ids]

    extraction: LatentExtractionResult | None = None
    if args.skip_extraction:
        vectors, metadata_rows = load_existing_vectors(output_dir)
        extraction = LatentExtractionResult(
            vectors_path=paths["pooled_vectors"],
            metadata_rows=metadata_rows,
            layer_summary_rows=[],
            failure_rows=[],
            layers=sorted({int(row["layer_id"]) for row in metadata_rows}),
            pooling_methods=sorted({str(row["pooling_method"]) for row in metadata_rows}),
            vector_dim=int(vectors.shape[1]) if vectors.ndim == 2 and vectors.shape[1] else None,
        )
    else:
        model = None if args.dry_run else resolve_model(config, args)
        extraction = extract_latent_vectors(records, model, config, output_dir, args)
        if not args.dry_run:
            write_extraction_outputs(extraction, output_dir)
        vectors = np.load(extraction.vectors_path, mmap_mode="r") if extraction.vectors_path.exists() else np.zeros((0, 0), dtype=np.float32)
        metadata_rows = extraction.metadata_rows

    outputs: E2Outputs | None = None
    if not args.skip_metrics and not args.skip_analysis:
        outputs = run_analyses(
            vectors,
            metadata_rows,
            pair_labels,
            config,
            progress_disable=not progress_enabled(args),
        )
        if not args.dry_run:
            write_e2_outputs(output_dir, outputs, extraction, config)
            metadata = run_metadata(config_path, config, records, paths, bool(args.debug_max_samples or config.get("run", {}).get("debug_max_samples")))
            write_json(paths["metadata"], metadata)
    elif not args.dry_run:
        write_csv(paths["behavior_pair_labels"], pair_labels, PAIR_LABEL_FIELDS)

    print_summary(config, outputs, extraction)


if __name__ == "__main__":
    main()
