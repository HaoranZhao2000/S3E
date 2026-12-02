#!/usr/bin/env python3
"""Audit option-order effects and matched cross-model contrasts from compact CSVs.

Inputs are ``preserve_anchor_layer_mean_item_scores.csv`` files produced by
``compute_public_preserve_anchor_delta_lex.py``.  This script does not read
hidden-state vectors, load models, or use a GPU.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np


REQUIRED_FIELDS = {
    "subset_id",
    "source",
    "stress_type",
    "preserve_anchor_delta_original",
    "preserve_anchor_delta_swapped",
    "preserve_anchor_delta_paired_mean",
}

MODEL_SUMMARY_FIELDS = [
    "model_alias",
    "scope",
    "group",
    "n_items",
    "mean_delta_original",
    "ci_low_95_delta_original",
    "ci_high_95_delta_original",
    "pct_items_original_gt_0",
    "mean_delta_swapped",
    "ci_low_95_delta_swapped",
    "ci_high_95_delta_swapped",
    "pct_items_swapped_gt_0",
    "mean_delta_order_balanced",
    "ci_low_95_delta_order_balanced",
    "ci_high_95_delta_order_balanced",
    "pct_items_order_balanced_gt_0",
    "mean_swapped_minus_original",
    "ci_low_95_swapped_minus_original",
    "ci_high_95_swapped_minus_original",
    "pct_items_swapped_gt_original",
    "pct_items_both_orders_gt_0",
]

CONTRAST_FIELDS = [
    "model_a",
    "model_b",
    "contrast_direction",
    "scope",
    "group",
    "n_matched_items",
    "mean_b_minus_a_original",
    "ci_low_95_b_minus_a_original",
    "ci_high_95_b_minus_a_original",
    "pct_items_b_gt_a_original",
    "mean_b_minus_a_swapped",
    "ci_low_95_b_minus_a_swapped",
    "ci_high_95_b_minus_a_swapped",
    "pct_items_b_gt_a_swapped",
    "mean_b_minus_a_order_balanced",
    "ci_low_95_b_minus_a_order_balanced",
    "ci_high_95_b_minus_a_order_balanced",
    "pct_items_b_gt_a_order_balanced",
    "mean_b_minus_a_order_interaction",
    "ci_low_95_b_minus_a_order_interaction",
    "ci_high_95_b_minus_a_order_interaction",
]

MATCHED_ITEM_FIELDS = [
    "model_a",
    "model_b",
    "subset_id",
    "source",
    "stress_type",
    "a_original",
    "b_original",
    "b_minus_a_original",
    "a_swapped",
    "b_swapped",
    "b_minus_a_swapped",
    "a_order_balanced",
    "b_order_balanced",
    "b_minus_a_order_balanced",
    "a_order_interaction",
    "b_order_interaction",
    "b_minus_a_order_interaction",
]


def parse_input_spec(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("input must use alias=/path/to/item_scores.csv")
    alias, path = value.split("=", 1)
    alias = alias.strip()
    if not alias or not path.strip():
        raise argparse.ArgumentTypeError("input alias and path must both be non-empty")
    return alias, Path(path)


def parse_contrast_spec(value: str) -> tuple[str, str]:
    if ":" not in value:
        raise argparse.ArgumentTypeError("contrast must use model_a:model_b")
    model_a, model_b = (item.strip() for item in value.split(":", 1))
    if not model_a or not model_b or model_a == model_b:
        raise argparse.ArgumentTypeError("contrast requires two distinct aliases")
    return model_a, model_b


def read_model_rows(path: Path, *, alias: str) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    output: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_FIELDS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing fields: {sorted(missing)}")
        for row in reader:
            subset_id = str(row.get("subset_id") or "")
            if not subset_id:
                raise ValueError(f"{path} contains a row without subset_id")
            if subset_id in output:
                raise ValueError(f"{path} contains duplicate subset_id: {subset_id}")
            original = float(row["preserve_anchor_delta_original"])
            swapped = float(row["preserve_anchor_delta_swapped"])
            paired = float(row["preserve_anchor_delta_paired_mean"])
            values = (original, swapped, paired)
            if not all(np.isfinite(value) for value in values):
                raise ValueError(f"{path} contains non-finite values for {subset_id}")
            expected_paired = 0.5 * (original + swapped)
            if not math.isclose(paired, expected_paired, rel_tol=1e-6, abs_tol=1e-7):
                raise ValueError(
                    f"paired mean mismatch for {alias}/{subset_id}: "
                    f"stored={paired}, expected={expected_paired}"
                )
            output[subset_id] = {
                "subset_id": subset_id,
                "source": str(row.get("source") or ""),
                "stress_type": str(row.get("stress_type") or ""),
                "original": original,
                "swapped": swapped,
                "order_balanced": paired,
                "order_interaction": swapped - original,
            }
    if not output:
        raise ValueError(f"{path} contains no data rows")
    return output


def bootstrap_mean_ci(
    values: Sequence[float] | np.ndarray,
    *,
    iterations: int,
    seed: int,
) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    if len(array) == 0:
        return float("nan"), float("nan")
    if len(array) == 1 or iterations <= 0:
        mean = float(np.mean(array))
        return mean, mean
    rng = np.random.default_rng(seed)
    means = np.empty(iterations, dtype=np.float64)
    for index in range(iterations):
        means[index] = float(np.mean(rng.choice(array, size=len(array), replace=True)))
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def _values(rows: Sequence[dict[str, Any]], field: str) -> np.ndarray:
    return np.asarray([float(row[field]) for row in rows], dtype=np.float64)


def summarize_model_rows(
    alias: str,
    rows: Sequence[dict[str, Any]],
    *,
    scope: str,
    group: str,
    bootstrap_iterations: int,
    seed: int,
) -> dict[str, Any]:
    original = _values(rows, "original")
    swapped = _values(rows, "swapped")
    balanced = _values(rows, "order_balanced")
    interaction = swapped - original
    original_ci = bootstrap_mean_ci(original, iterations=bootstrap_iterations, seed=seed)
    swapped_ci = bootstrap_mean_ci(swapped, iterations=bootstrap_iterations, seed=seed + 1)
    balanced_ci = bootstrap_mean_ci(balanced, iterations=bootstrap_iterations, seed=seed + 2)
    interaction_ci = bootstrap_mean_ci(
        interaction,
        iterations=bootstrap_iterations,
        seed=seed + 3,
    )
    return {
        "model_alias": alias,
        "scope": scope,
        "group": group,
        "n_items": len(rows),
        "mean_delta_original": float(np.mean(original)),
        "ci_low_95_delta_original": original_ci[0],
        "ci_high_95_delta_original": original_ci[1],
        "pct_items_original_gt_0": float(np.mean(original > 0)),
        "mean_delta_swapped": float(np.mean(swapped)),
        "ci_low_95_delta_swapped": swapped_ci[0],
        "ci_high_95_delta_swapped": swapped_ci[1],
        "pct_items_swapped_gt_0": float(np.mean(swapped > 0)),
        "mean_delta_order_balanced": float(np.mean(balanced)),
        "ci_low_95_delta_order_balanced": balanced_ci[0],
        "ci_high_95_delta_order_balanced": balanced_ci[1],
        "pct_items_order_balanced_gt_0": float(np.mean(balanced > 0)),
        "mean_swapped_minus_original": float(np.mean(interaction)),
        "ci_low_95_swapped_minus_original": interaction_ci[0],
        "ci_high_95_swapped_minus_original": interaction_ci[1],
        "pct_items_swapped_gt_original": float(np.mean(swapped > original)),
        "pct_items_both_orders_gt_0": float(np.mean((original > 0) & (swapped > 0))),
    }


def build_model_summaries(
    inputs: dict[str, dict[str, dict[str, Any]]],
    *,
    bootstrap_iterations: int,
    seed: int,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for model_index, (alias, by_id) in enumerate(inputs.items()):
        rows = list(by_id.values())
        model_seed = seed + model_index * 10_000
        output.append(
            summarize_model_rows(
                alias,
                rows,
                scope="overall",
                group="overall",
                bootstrap_iterations=bootstrap_iterations,
                seed=model_seed,
            )
        )
        stress_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            stress_groups[str(row.get("stress_type") or "unknown")].append(row)
        for group_index, (group, group_rows) in enumerate(sorted(stress_groups.items())):
            output.append(
                summarize_model_rows(
                    alias,
                    group_rows,
                    scope="stress_type",
                    group=group,
                    bootstrap_iterations=bootstrap_iterations,
                    seed=model_seed + 100 + group_index * 10,
                )
            )
    return output


def build_matched_rows(
    model_a: str,
    model_b: str,
    rows_a: dict[str, dict[str, Any]],
    rows_b: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for subset_id in sorted(set(rows_a) & set(rows_b)):
        row_a, row_b = rows_a[subset_id], rows_b[subset_id]
        for field in ("source", "stress_type"):
            if row_a[field] != row_b[field]:
                raise ValueError(
                    f"matched metadata mismatch for {subset_id}/{field}: "
                    f"{row_a[field]} != {row_b[field]}"
                )
        output.append(
            {
                "model_a": model_a,
                "model_b": model_b,
                "subset_id": subset_id,
                "source": row_a["source"],
                "stress_type": row_a["stress_type"],
                "a_original": row_a["original"],
                "b_original": row_b["original"],
                "b_minus_a_original": row_b["original"] - row_a["original"],
                "a_swapped": row_a["swapped"],
                "b_swapped": row_b["swapped"],
                "b_minus_a_swapped": row_b["swapped"] - row_a["swapped"],
                "a_order_balanced": row_a["order_balanced"],
                "b_order_balanced": row_b["order_balanced"],
                "b_minus_a_order_balanced": (
                    row_b["order_balanced"] - row_a["order_balanced"]
                ),
                "a_order_interaction": row_a["order_interaction"],
                "b_order_interaction": row_b["order_interaction"],
                "b_minus_a_order_interaction": (
                    row_b["order_interaction"] - row_a["order_interaction"]
                ),
            }
        )
    if not output:
        raise RuntimeError(f"no matched subset_ids for contrast {model_a}:{model_b}")
    return output


def summarize_contrast_rows(
    model_a: str,
    model_b: str,
    rows: Sequence[dict[str, Any]],
    *,
    scope: str,
    group: str,
    bootstrap_iterations: int,
    seed: int,
) -> dict[str, Any]:
    fields = {
        "original": "b_minus_a_original",
        "swapped": "b_minus_a_swapped",
        "order_balanced": "b_minus_a_order_balanced",
        "order_interaction": "b_minus_a_order_interaction",
    }
    arrays = {name: _values(rows, field) for name, field in fields.items()}
    cis = {
        name: bootstrap_mean_ci(values, iterations=bootstrap_iterations, seed=seed + index)
        for index, (name, values) in enumerate(arrays.items())
    }
    return {
        "model_a": model_a,
        "model_b": model_b,
        "contrast_direction": f"{model_b}_minus_{model_a}",
        "scope": scope,
        "group": group,
        "n_matched_items": len(rows),
        "mean_b_minus_a_original": float(np.mean(arrays["original"])),
        "ci_low_95_b_minus_a_original": cis["original"][0],
        "ci_high_95_b_minus_a_original": cis["original"][1],
        "pct_items_b_gt_a_original": float(np.mean(arrays["original"] > 0)),
        "mean_b_minus_a_swapped": float(np.mean(arrays["swapped"])),
        "ci_low_95_b_minus_a_swapped": cis["swapped"][0],
        "ci_high_95_b_minus_a_swapped": cis["swapped"][1],
        "pct_items_b_gt_a_swapped": float(np.mean(arrays["swapped"] > 0)),
        "mean_b_minus_a_order_balanced": float(np.mean(arrays["order_balanced"])),
        "ci_low_95_b_minus_a_order_balanced": cis["order_balanced"][0],
        "ci_high_95_b_minus_a_order_balanced": cis["order_balanced"][1],
        "pct_items_b_gt_a_order_balanced": float(np.mean(arrays["order_balanced"] > 0)),
        "mean_b_minus_a_order_interaction": float(np.mean(arrays["order_interaction"])),
        "ci_low_95_b_minus_a_order_interaction": cis["order_interaction"][0],
        "ci_high_95_b_minus_a_order_interaction": cis["order_interaction"][1],
    }


def build_contrast_summaries(
    model_a: str,
    model_b: str,
    matched_rows: Sequence[dict[str, Any]],
    *,
    bootstrap_iterations: int,
    seed: int,
) -> list[dict[str, Any]]:
    output = [
        summarize_contrast_rows(
            model_a,
            model_b,
            matched_rows,
            scope="overall",
            group="overall",
            bootstrap_iterations=bootstrap_iterations,
            seed=seed,
        )
    ]
    stress_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in matched_rows:
        stress_groups[str(row.get("stress_type") or "unknown")].append(row)
    for group_index, (group, group_rows) in enumerate(sorted(stress_groups.items())):
        output.append(
            summarize_contrast_rows(
                model_a,
                model_b,
                group_rows,
                scope="stress_type",
                group=group,
                bootstrap_iterations=bootstrap_iterations,
                seed=seed + 100 + group_index * 10,
            )
        )
    return output


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def write_report(
    path: Path,
    model_summaries: Sequence[dict[str, Any]],
    contrast_summaries: Sequence[dict[str, Any]],
) -> None:
    overall_models = [row for row in model_summaries if row["scope"] == "overall"]
    overall_contrasts = [row for row in contrast_summaries if row["scope"] == "overall"]
    lines = [
        "# Preserve-Anchor Order and Matched-Model Audit",
        "",
        "> These results use the paper's preserve-anchored fixed-band structural estimand.",
        "",
        "## Per-model option-order effects",
        "",
        "| model | n | original [95% CI] | swapped [95% CI] | balanced [95% CI] | both > 0 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in overall_models:
        lines.append(
            f"| {row['model_alias']} | {row['n_items']} | "
            f"{row['mean_delta_original']:.8f} "
            f"[{row['ci_low_95_delta_original']:.8f}, {row['ci_high_95_delta_original']:.8f}] | "
            f"{row['mean_delta_swapped']:.8f} "
            f"[{row['ci_low_95_delta_swapped']:.8f}, {row['ci_high_95_delta_swapped']:.8f}] | "
            f"{row['mean_delta_order_balanced']:.8f} "
            f"[{row['ci_low_95_delta_order_balanced']:.8f}, "
            f"{row['ci_high_95_delta_order_balanced']:.8f}] | "
            f"{row['pct_items_both_orders_gt_0']:.4f} |"
        )
    if overall_contrasts:
        lines.extend(
            [
                "",
                "## Matched model contrasts",
                "",
                "| contrast | matched n | original | swapped | balanced | interaction |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in overall_contrasts:
            lines.append(
                f"| {row['contrast_direction']} | {row['n_matched_items']} | "
                f"{row['mean_b_minus_a_original']:.8f} | "
                f"{row['mean_b_minus_a_swapped']:.8f} | "
                f"{row['mean_b_minus_a_order_balanced']:.8f} | "
                f"{row['mean_b_minus_a_order_interaction']:.8f} |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_audit(
    input_specs: Sequence[tuple[str, Path]],
    output_dir: Path,
    *,
    contrast_specs: Sequence[tuple[str, str]],
    bootstrap_iterations: int,
    seed: int,
) -> dict[str, Any]:
    aliases = [alias for alias, _ in input_specs]
    duplicate_aliases = sorted(alias for alias, count in Counter(aliases).items() if count > 1)
    if duplicate_aliases:
        raise ValueError(f"duplicate input aliases: {duplicate_aliases}")
    inputs = {
        alias: read_model_rows(path, alias=alias)
        for alias, path in input_specs
    }
    if not contrast_specs:
        contrast_specs = list(itertools.combinations(inputs, 2))
    for model_a, model_b in contrast_specs:
        missing = {model_a, model_b} - set(inputs)
        if missing:
            raise ValueError(f"contrast references missing input aliases: {sorted(missing)}")

    model_summaries = build_model_summaries(
        inputs,
        bootstrap_iterations=bootstrap_iterations,
        seed=seed,
    )
    all_matched_rows: list[dict[str, Any]] = []
    contrast_summaries: list[dict[str, Any]] = []
    for contrast_index, (model_a, model_b) in enumerate(contrast_specs):
        matched_rows = build_matched_rows(model_a, model_b, inputs[model_a], inputs[model_b])
        all_matched_rows.extend(matched_rows)
        contrast_summaries.extend(
            build_contrast_summaries(
                model_a,
                model_b,
                matched_rows,
                bootstrap_iterations=bootstrap_iterations,
                seed=seed + 100_000 + contrast_index * 10_000,
            )
        )

    manifest = {
        "definition_note": (
            "Audit of the paper's preserve-anchored fixed-band structural estimand."
        ),
        "inputs": {
            alias: {"path": str(path.resolve()), "n_items": len(inputs[alias])}
            for alias, path in input_specs
        },
        "contrasts": [f"{model_a}:{model_b}" for model_a, model_b in contrast_specs],
        "bootstrap_iterations": bootstrap_iterations,
        "bootstrap_seed": seed,
        "matched_counts": {
            f"{row['model_a']}:{row['model_b']}": row["n_matched_items"]
            for row in contrast_summaries
            if row["scope"] == "overall"
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "per_model_order_summary.csv", model_summaries, MODEL_SUMMARY_FIELDS)
    write_csv(output_dir / "matched_model_contrasts.csv", contrast_summaries, CONTRAST_FIELDS)
    write_csv(output_dir / "matched_item_differences.csv", all_matched_rows, MATCHED_ITEM_FIELDS)
    (output_dir / "order_and_scaling_audit.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_report(
        output_dir / "order_and_scaling_report.md",
        model_summaries,
        contrast_summaries,
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", type=parse_input_spec, required=True)
    parser.add_argument("--contrast", action="append", type=parse_contrast_spec, default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-iterations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = run_audit(
        args.input,
        args.output_dir,
        contrast_specs=args.contrast,
        bootstrap_iterations=args.bootstrap_iterations,
        seed=args.seed,
    )
    print("Preserve-anchor order and matched-model audit complete.")
    print(f"- inputs: {manifest['inputs']}")
    print(f"- contrasts: {manifest['contrasts']}")
    print(f"- matched counts: {manifest['matched_counts']}")
    print(f"- output directory: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
