#!/usr/bin/env python3
"""Export the paper's paired fixed-band displacement (Methods, Eqs. 1--3).

This utility computes the preserve-anchored geometry reported in the paper:

    0.5 * sum_order[
        d(h_stress, h_preserve) - d(h_lexical, h_preserve)
    ]

The input is an existing E4 model directory containing
``decision_state_metadata.jsonl`` and ``decision_state_vectors.npy``.  No model
is loaded and no GPU is used.  Layers must be supplied explicitly to prevent an
accidental, expensive all-layer scan and to make the layer-selection rule
auditable.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np


METRIC_NAME = "preserve_anchor_stress_minus_lexical"
METRIC_FORMULA = (
    "0.5 * sum_order[d(h_stress,h_preserve) - "
    "d(h_lexical,h_preserve)]"
)
PAPER_PRESERVE_ANCHORED_ESTIMAND = True

STRESS_ORIGINAL = "structured_stress_original"
STRESS_SWAPPED = "structured_stress_swapped"
PRESERVE_ORIGINAL = "preserve_original"
PRESERVE_SWAPPED = "preserve_swapped"
LEXICAL_ORIGINAL = "lexical_original"
LEXICAL_SWAPPED = "lexical_swapped"
REQUIRED_CONDITIONS = (
    STRESS_ORIGINAL,
    STRESS_SWAPPED,
    PRESERVE_ORIGINAL,
    PRESERVE_SWAPPED,
    LEXICAL_ORIGINAL,
    LEXICAL_SWAPPED,
)

ITEM_FIELDS = [
    "metric_name",
    "model_alias",
    "subset_id",
    "source",
    "stress_type",
    "behavior_group",
    "layer_id",
    "stress_original_distance_to_preserve",
    "lexical_original_distance_to_preserve",
    "preserve_anchor_delta_original",
    "stress_swapped_distance_to_preserve",
    "lexical_swapped_distance_to_preserve",
    "preserve_anchor_delta_swapped",
    "preserve_anchor_delta_paired_mean",
    "original_minus_swapped_delta",
]

SUMMARY_FIELDS = [
    "metric_name",
    "model_alias",
    "scope",
    "group",
    "layer_id",
    "n_items",
    "mean_stress_original_distance_to_preserve",
    "mean_lexical_original_distance_to_preserve",
    "mean_preserve_anchor_delta_original",
    "mean_stress_swapped_distance_to_preserve",
    "mean_lexical_swapped_distance_to_preserve",
    "mean_preserve_anchor_delta_swapped",
    "mean_preserve_anchor_delta_paired",
    "median_preserve_anchor_delta_paired",
    "std_preserve_anchor_delta_paired",
    "sem_preserve_anchor_delta_paired",
    "ci_low_95_paired_mean",
    "ci_high_95_paired_mean",
    "pct_items_delta_gt_0",
    "ci_excludes_zero",
]


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def parse_int_csv(value: str) -> set[int]:
    parsed: set[int] = set()
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            start_text, end_text = item.split("-", 1)
            start, end = int(start_text), int(end_text)
            if start < 0 or end < start:
                raise argparse.ArgumentTypeError(f"invalid inclusive layer range: {item}")
            parsed.update(range(start, end + 1))
        else:
            layer = int(item)
            if layer < 0:
                raise argparse.ArgumentTypeError(f"layer must be non-negative: {layer}")
            parsed.add(layer)
    if not parsed:
        raise argparse.ArgumentTypeError("--layers must contain at least one integer")
    return parsed


def parse_str_csv(value: str) -> set[str]:
    parsed = {item.strip() for item in value.split(",") if item.strip()}
    if not parsed:
        raise argparse.ArgumentTypeError("value must contain at least one item")
    return parsed


def load_selected_metadata(
    metadata_path: Path,
    *,
    layers: set[int],
    behavior_groups: set[str],
) -> tuple[dict[tuple[str, int], dict[str, dict[str, Any]]], dict[str, Any]]:
    selected: dict[tuple[str, int], dict[str, dict[str, Any]]] = defaultdict(dict)
    condition_counts: Counter[str] = Counter()
    behavior_counts: Counter[str] = Counter()
    config_hashes: set[str] = set()
    prompt_versions: set[str] = set()
    model_aliases: set[str] = set()
    selected_rows = 0

    for row in read_jsonl(metadata_path):
        condition = str(row.get("condition_name") or "")
        if condition not in REQUIRED_CONDITIONS:
            continue
        layer_id = int(row.get("layer_id", row.get("layer", -1)))
        if layer_id not in layers:
            continue
        behavior_group = str(row.get("behavior_group") or "")
        if behavior_group not in behavior_groups:
            continue
        subset_id = str(row.get("subset_id") or "")
        if not subset_id:
            raise ValueError("selected metadata row is missing subset_id")
        if "vector_index" not in row:
            raise ValueError(f"selected row {subset_id}/{condition} is missing vector_index")

        key = (subset_id, layer_id)
        prior = selected[key].get(condition)
        if prior is not None and int(prior["vector_index"]) != int(row["vector_index"]):
            raise ValueError(
                f"duplicate metadata condition with different vectors: {key}/{condition}"
            )
        selected[key][condition] = {
            "vector_index": int(row["vector_index"]),
            "model_alias": str(row.get("model_alias") or ""),
            "source": str(row.get("source") or ""),
            "stress_type": str(row.get("stress_type") or ""),
            "behavior_group": behavior_group,
        }
        condition_counts[condition] += 1
        behavior_counts[behavior_group] += 1
        config_hashes.add(str(row.get("config_hash") or ""))
        prompt_versions.add(str(row.get("prompt_version") or ""))
        model_aliases.add(str(row.get("model_alias") or ""))
        selected_rows += 1

    incomplete_condition_counts: Counter[str] = Counter()
    complete_groups = 0
    complete_layer_counts: Counter[int] = Counter()
    for (_, layer_id), rows in selected.items():
        missing = set(REQUIRED_CONDITIONS) - set(rows)
        if missing:
            incomplete_condition_counts.update(missing)
        else:
            complete_groups += 1
            complete_layer_counts[layer_id] += 1

    audit = {
        "selected_metadata_rows": selected_rows,
        "selected_sample_layer_groups": len(selected),
        "complete_sample_layer_groups": complete_groups,
        "complete_group_counts_by_layer": dict(sorted(complete_layer_counts.items())),
        "incomplete_sample_layer_groups": len(selected) - complete_groups,
        "missing_condition_group_counts": dict(sorted(incomplete_condition_counts.items())),
        "condition_row_counts": dict(sorted(condition_counts.items())),
        "behavior_group_row_counts": dict(sorted(behavior_counts.items())),
        "config_hashes": sorted(config_hashes),
        "prompt_versions": sorted(prompt_versions),
        "model_aliases": sorted(model_aliases),
    }
    return selected, audit


def cosine_distance_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    dots = np.einsum("ij,ij->i", a, b, dtype=np.float32)
    norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    if np.any(norms == 0):
        raise ValueError("zero-norm state encountered in selected vectors")
    return 1.0 - dots / norms


def _block_vectors(vectors: np.ndarray, indices: Sequence[int]) -> np.ndarray:
    if not indices:
        return np.empty((0, int(vectors.shape[1])), dtype=np.float32)
    max_index = max(indices)
    min_index = min(indices)
    if min_index < 0 or max_index >= len(vectors):
        raise IndexError(
            f"metadata vector index outside vector array: min={min_index}, "
            f"max={max_index}, n_vectors={len(vectors)}"
        )
    return np.asarray(vectors[list(indices)], dtype=np.float32)


def build_item_rows(
    vectors: np.ndarray,
    selected: dict[tuple[str, int], dict[str, dict[str, Any]]],
    *,
    block_size: int,
) -> list[dict[str, Any]]:
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    complete = [
        (key, rows)
        for key, rows in sorted(selected.items())
        if set(REQUIRED_CONDITIONS).issubset(rows)
    ]
    output: list[dict[str, Any]] = []

    for start in range(0, len(complete), block_size):
        block = complete[start : start + block_size]

        def states(condition: str) -> np.ndarray:
            indices = [int(rows[condition]["vector_index"]) for _, rows in block]
            return _block_vectors(vectors, indices)

        preserve_original = states(PRESERVE_ORIGINAL)
        preserve_swapped = states(PRESERVE_SWAPPED)
        stress_original = cosine_distance_rows(states(STRESS_ORIGINAL), preserve_original)
        lexical_original = cosine_distance_rows(states(LEXICAL_ORIGINAL), preserve_original)
        stress_swapped = cosine_distance_rows(states(STRESS_SWAPPED), preserve_swapped)
        lexical_swapped = cosine_distance_rows(states(LEXICAL_SWAPPED), preserve_swapped)
        delta_original = stress_original - lexical_original
        delta_swapped = stress_swapped - lexical_swapped
        paired = 0.5 * (delta_original + delta_swapped)

        for offset, ((subset_id, layer_id), rows) in enumerate(block):
            meta = rows[STRESS_ORIGINAL]
            values = (
                stress_original[offset],
                lexical_original[offset],
                delta_original[offset],
                stress_swapped[offset],
                lexical_swapped[offset],
                delta_swapped[offset],
                paired[offset],
            )
            if not all(np.isfinite(value) for value in values):
                raise ValueError(f"non-finite metric for {subset_id}/layer{layer_id}")
            output.append(
                {
                    "metric_name": METRIC_NAME,
                    "model_alias": str(meta.get("model_alias") or ""),
                    "subset_id": subset_id,
                    "source": str(meta.get("source") or ""),
                    "stress_type": str(meta.get("stress_type") or ""),
                    "behavior_group": str(meta.get("behavior_group") or ""),
                    "layer_id": layer_id,
                    "stress_original_distance_to_preserve": float(stress_original[offset]),
                    "lexical_original_distance_to_preserve": float(lexical_original[offset]),
                    "preserve_anchor_delta_original": float(delta_original[offset]),
                    "stress_swapped_distance_to_preserve": float(stress_swapped[offset]),
                    "lexical_swapped_distance_to_preserve": float(lexical_swapped[offset]),
                    "preserve_anchor_delta_swapped": float(delta_swapped[offset]),
                    "preserve_anchor_delta_paired_mean": float(paired[offset]),
                    "original_minus_swapped_delta": float(
                        delta_original[offset] - delta_swapped[offset]
                    ),
                }
            )
    return output


def bootstrap_mean_ci(values: np.ndarray, *, iterations: int, seed: int) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return float("nan"), float("nan")
    if len(values) == 1 or iterations <= 0:
        mean = float(np.mean(values))
        return mean, mean
    rng = np.random.default_rng(seed)
    means = np.empty(iterations, dtype=np.float64)
    for index in range(iterations):
        means[index] = float(np.mean(rng.choice(values, size=len(values), replace=True)))
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def _values(rows: Sequence[dict[str, Any]], field: str) -> np.ndarray:
    return np.asarray([float(row[field]) for row in rows], dtype=np.float64)


def summarize_rows(
    rows: Sequence[dict[str, Any]],
    *,
    scope: str,
    group: str,
    layer_id: int | str,
    bootstrap_iterations: int,
    seed: int,
) -> dict[str, Any]:
    paired = _values(rows, "preserve_anchor_delta_paired_mean")
    low, high = bootstrap_mean_ci(paired, iterations=bootstrap_iterations, seed=seed)
    model_aliases = sorted({str(row["model_alias"]) for row in rows})
    model_alias = model_aliases[0] if len(model_aliases) == 1 else "+".join(model_aliases)
    return {
        "metric_name": str(rows[0].get("metric_name") or METRIC_NAME),
        "model_alias": model_alias,
        "scope": scope,
        "group": group,
        "layer_id": layer_id,
        "n_items": len(rows),
        "mean_stress_original_distance_to_preserve": float(
            np.mean(_values(rows, "stress_original_distance_to_preserve"))
        ),
        "mean_lexical_original_distance_to_preserve": float(
            np.mean(_values(rows, "lexical_original_distance_to_preserve"))
        ),
        "mean_preserve_anchor_delta_original": float(
            np.mean(_values(rows, "preserve_anchor_delta_original"))
        ),
        "mean_stress_swapped_distance_to_preserve": float(
            np.mean(_values(rows, "stress_swapped_distance_to_preserve"))
        ),
        "mean_lexical_swapped_distance_to_preserve": float(
            np.mean(_values(rows, "lexical_swapped_distance_to_preserve"))
        ),
        "mean_preserve_anchor_delta_swapped": float(
            np.mean(_values(rows, "preserve_anchor_delta_swapped"))
        ),
        "mean_preserve_anchor_delta_paired": float(np.mean(paired)),
        "median_preserve_anchor_delta_paired": float(np.median(paired)),
        "std_preserve_anchor_delta_paired": (
            float(np.std(paired, ddof=1)) if len(paired) > 1 else 0.0
        ),
        "sem_preserve_anchor_delta_paired": (
            float(np.std(paired, ddof=1) / math.sqrt(len(paired))) if len(paired) > 1 else 0.0
        ),
        "ci_low_95_paired_mean": low,
        "ci_high_95_paired_mean": high,
        "pct_items_delta_gt_0": float(np.mean(paired > 0)),
        "ci_excludes_zero": bool(low > 0 or high < 0),
    }


def build_summary_rows(
    item_rows: Sequence[dict[str, Any]],
    *,
    bootstrap_iterations: int,
    seed: int,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    by_layer: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in item_rows:
        by_layer[int(row["layer_id"])].append(row)
    for layer_id, layer_rows in sorted(by_layer.items()):
        output.append(
            summarize_rows(
                layer_rows,
                scope="overall",
                group="overall",
                layer_id=layer_id,
                bootstrap_iterations=bootstrap_iterations,
                seed=seed + layer_id,
            )
        )
        for field, scope in (("source", "source"), ("stress_type", "stress_type")):
            grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for row in layer_rows:
                grouped[str(row.get(field) or "unknown")].append(row)
            for group_index, (group, group_rows) in enumerate(sorted(grouped.items())):
                output.append(
                    summarize_rows(
                        group_rows,
                        scope=scope,
                        group=group,
                        layer_id=layer_id,
                        bootstrap_iterations=bootstrap_iterations,
                        seed=seed + layer_id * 100 + group_index,
                    )
                )
    return output


def build_layer_mean_item_rows(
    item_rows: Sequence[dict[str, Any]],
    *,
    required_layers: set[int],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Average selected layers within each item before inferential summaries."""
    by_subset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in item_rows:
        by_subset[str(row["subset_id"])].append(row)

    numeric_fields = [
        field
        for field in ITEM_FIELDS
        if field
        not in {
            "metric_name",
            "model_alias",
            "subset_id",
            "source",
            "stress_type",
            "behavior_group",
            "layer_id",
        }
    ]
    layer_label = "mean[" + ",".join(str(layer) for layer in sorted(required_layers)) + "]"
    output: list[dict[str, Any]] = []
    incomplete_items: dict[str, list[int]] = {}
    for subset_id, rows in sorted(by_subset.items()):
        actual_layers = {int(row["layer_id"]) for row in rows}
        missing_layers = sorted(required_layers - actual_layers)
        if missing_layers:
            incomplete_items[subset_id] = missing_layers
            continue
        selected_rows = [row for row in rows if int(row["layer_id"]) in required_layers]
        base = selected_rows[0]
        output_row = {
            "metric_name": f"{METRIC_NAME}_layer_mean",
            "model_alias": base["model_alias"],
            "subset_id": subset_id,
            "source": base["source"],
            "stress_type": base["stress_type"],
            "behavior_group": base["behavior_group"],
            "layer_id": layer_label,
        }
        for field in numeric_fields:
            output_row[field] = float(np.mean(_values(selected_rows, field)))
        output.append(output_row)

    audit = {
        "layer_label": layer_label,
        "required_layers": sorted(required_layers),
        "complete_items": len(output),
        "incomplete_items": len(incomplete_items),
        "incomplete_item_missing_layers": incomplete_items,
    }
    return output, audit


def build_layer_mean_summary_rows(
    rows: Sequence[dict[str, Any]],
    *,
    layer_label: str,
    bootstrap_iterations: int,
    seed: int,
) -> list[dict[str, Any]]:
    if not rows:
        return []
    output = [
        summarize_rows(
            rows,
            scope="layer_mean_overall",
            group="overall",
            layer_id=layer_label,
            bootstrap_iterations=bootstrap_iterations,
            seed=seed,
        )
    ]
    layer_mean_groups = (
        ("source", "layer_mean_source"),
        ("stress_type", "layer_mean_stress_type"),
    )
    for field, scope in layer_mean_groups:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            grouped[str(row.get(field) or "unknown")].append(row)
        for group_index, (group, group_rows) in enumerate(sorted(grouped.items())):
            output.append(
                summarize_rows(
                    group_rows,
                    scope=scope,
                    group=group,
                    layer_id=layer_label,
                    bootstrap_iterations=bootstrap_iterations,
                    seed=seed + group_index,
                )
            )
    return output


def write_csv(path: Path, rows: Sequence[dict[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def write_report(
    path: Path,
    manifest: dict[str, Any],
    summaries: Sequence[dict[str, Any]],
    layer_mean_summaries: Sequence[dict[str, Any]],
) -> None:
    overall = [row for row in summaries if row["scope"] == "overall"]
    lines = [
        "# Preserve-Anchored Stress-minus-Lexical Export",
        "",
        "> **Metric definition:** Preserve-anchored stress-minus-lexical geometry.",
        "> The formula and aggregation follow the paper's fixed-band structural analysis.",
        "",
        f"- metric: `{METRIC_NAME}`",
        f"- formula: `{METRIC_FORMULA}`",
        f"- model directory: `{manifest['model_dir']}`",
        f"- selected layers: `{manifest['selected_layers']}`",
        f"- behavior groups: `{manifest['behavior_groups']}`",
        (
            "- complete sample-layer units: "
            f"`{manifest['metadata_audit']['complete_sample_layer_groups']}`"
        ),
        (
            "- incomplete sample-layer units: "
            f"`{manifest['metadata_audit']['incomplete_sample_layer_groups']}`"
        ),
        "",
        "## Overall paired results",
        "",
        "| layer | n | paired mean | 95% CI | % items > 0 |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in overall:
        lines.append(
            f"| {row['layer_id']} | {row['n_items']} | "
            f"{row['mean_preserve_anchor_delta_paired']:.8f} | "
            f"[{row['ci_low_95_paired_mean']:.8f}, {row['ci_high_95_paired_mean']:.8f}] | "
            f"{row['pct_items_delta_gt_0']:.4f} |"
        )
    layer_mean_overall = [
        row for row in layer_mean_summaries if row["scope"] == "layer_mean_overall"
    ]
    if layer_mean_overall:
        row = layer_mean_overall[0]
        lines.extend(
            [
                "",
                "## Item-level mean across the selected layer band",
                "",
                (
                    "Each source item is averaged across layers first; the bootstrap "
                    "unit remains the source item."
                ),
                "",
                "| layers | n | paired mean | 95% CI | % items > 0 |",
                "| --- | ---: | ---: | ---: | ---: |",
                (
                    f"| {row['layer_id']} | {row['n_items']} | "
                    f"{row['mean_preserve_anchor_delta_paired']:.8f} | "
                    f"[{row['ci_low_95_paired_mean']:.8f}, "
                    f"{row['ci_high_95_paired_mean']:.8f}] | "
                    f"{row['pct_items_delta_gt_0']:.4f} |"
                ),
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_export(
    model_dir: Path,
    output_dir: Path,
    *,
    layers: set[int],
    behavior_groups: set[str],
    bootstrap_iterations: int,
    seed: int,
    block_size: int,
) -> dict[str, Any]:
    metadata_path = model_dir / "decision_state_metadata.jsonl"
    vector_path = model_dir / "decision_state_vectors.npy"
    if not metadata_path.is_file():
        raise FileNotFoundError(metadata_path)
    if not vector_path.is_file():
        raise FileNotFoundError(vector_path)

    selected, metadata_audit = load_selected_metadata(
        metadata_path,
        layers=layers,
        behavior_groups=behavior_groups,
    )
    if metadata_audit["complete_sample_layer_groups"] == 0:
        raise RuntimeError("no complete sample-layer groups matched the requested filters")
    complete_layers = {
        int(layer_id) for layer_id in metadata_audit["complete_group_counts_by_layer"]
    }
    missing_layers = sorted(layers - complete_layers)
    if missing_layers:
        raise RuntimeError(f"requested layers have no complete matched groups: {missing_layers}")

    vectors = np.load(vector_path, mmap_mode="r")
    if vectors.ndim != 2:
        raise ValueError(f"expected a 2-D vector array, got shape {vectors.shape}")
    item_rows = build_item_rows(vectors, selected, block_size=block_size)
    summary_rows = build_summary_rows(
        item_rows,
        bootstrap_iterations=bootstrap_iterations,
        seed=seed,
    )
    layer_mean_item_rows, layer_mean_audit = build_layer_mean_item_rows(
        item_rows,
        required_layers=layers,
    )
    layer_mean_summary_rows = build_layer_mean_summary_rows(
        layer_mean_item_rows,
        layer_label=layer_mean_audit["layer_label"],
        bootstrap_iterations=bootstrap_iterations,
        seed=seed + 100_000,
    )

    manifest = {
        "metric_name": METRIC_NAME,
        "metric_formula": METRIC_FORMULA,
        "paper_preserve_anchored_estimand": PAPER_PRESERVE_ANCHORED_ESTIMAND,
        "definition_note": (
            "This output implements the paper's preserve-anchored, "
            "fixed-band structural estimand."
        ),
        "model_dir": str(model_dir.resolve()),
        "metadata_path": str(metadata_path.resolve()),
        "vector_path": str(vector_path.resolve()),
        "vector_shape": list(vectors.shape),
        "vector_dtype": str(vectors.dtype),
        "selected_layers": sorted(layers),
        "behavior_groups": sorted(behavior_groups),
        "bootstrap_iterations": bootstrap_iterations,
        "bootstrap_seed": seed,
        "block_size": block_size,
        "metadata_audit": metadata_audit,
        "n_item_rows": len(item_rows),
        "layer_mean_audit": layer_mean_audit,
        "n_layer_mean_item_rows": len(layer_mean_item_rows),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "preserve_anchor_item_scores.csv", item_rows, ITEM_FIELDS)
    write_csv(output_dir / "preserve_anchor_summary.csv", summary_rows, SUMMARY_FIELDS)
    write_csv(
        output_dir / "preserve_anchor_layer_mean_item_scores.csv",
        layer_mean_item_rows,
        ITEM_FIELDS,
    )
    write_csv(
        output_dir / "preserve_anchor_layer_mean_summary.csv",
        layer_mean_summary_rows,
        SUMMARY_FIELDS,
    )
    (output_dir / "definition_and_audit.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_report(
        output_dir / "preserve_anchor_report.md",
        manifest,
        summary_rows,
        layer_mean_summary_rows,
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--layers",
        type=parse_int_csv,
        required=True,
        help=(
            "Frozen layer ids/ranges, e.g. 32 or 18-35. "
            "There is intentionally no all-layer default."
        ),
    )
    parser.add_argument(
        "--behavior-groups",
        type=parse_str_csv,
        default={"strict_correct"},
    )
    parser.add_argument("--bootstrap-iterations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--block-size", type=int, default=256)
    args = parser.parse_args()

    manifest = run_export(
        args.model_dir,
        args.output_dir,
        layers=args.layers,
        behavior_groups=args.behavior_groups,
        bootstrap_iterations=args.bootstrap_iterations,
        seed=args.seed,
        block_size=args.block_size,
    )
    print("Preserve-anchored paired export complete.")
    print("- estimand: paper preserve-anchored fixed-band structural geometry")
    print(f"- metric: {manifest['metric_name']}")
    print(f"- layers: {manifest['selected_layers']}")
    print(f"- item rows: {manifest['n_item_rows']}")
    print(f"- output directory: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
