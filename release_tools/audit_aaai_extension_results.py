#!/usr/bin/env python3
"""Create matched, bootstrap-audited contrasts for AAAI extension runs."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


VALUE_FIELD = "preserve_anchor_delta_paired_mean"


def load_scores(path: Path) -> dict[str, float]:
    scores: dict[str, float] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            subset_id = str(row.get("subset_id") or "")
            if not subset_id:
                continue
            value = float(row[VALUE_FIELD])
            if not math.isfinite(value):
                raise ValueError(f"Non-finite score for {subset_id} in {path}")
            if subset_id in scores:
                raise ValueError(f"Duplicate subset_id {subset_id} in {path}")
            scores[subset_id] = value
    if not scores:
        raise ValueError(f"No item scores found in {path}")
    return scores


def bootstrap_mean_ci(values: np.ndarray, iterations: int, seed: int) -> tuple[float, float]:
    if len(values) == 0:
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    means = np.empty(iterations, dtype=np.float64)
    for index in range(iterations):
        sample = rng.integers(0, len(values), size=len(values))
        means[index] = float(np.mean(values[sample]))
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def paired_contrast(
    left_name: str,
    left: dict[str, float],
    right_name: str,
    right: dict[str, float],
    *,
    iterations: int,
    seed: int,
) -> dict[str, Any]:
    common = sorted(set(left) & set(right))
    if not common:
        raise ValueError(f"No common subset ids for {left_name} and {right_name}")
    left_values = np.asarray([left[subset_id] for subset_id in common], dtype=np.float64)
    right_values = np.asarray([right[subset_id] for subset_id in common], dtype=np.float64)
    differences = left_values - right_values
    ci_low, ci_high = bootstrap_mean_ci(differences, iterations, seed)
    return {
        "left": left_name,
        "right": right_name,
        "contrast": f"{left_name}_minus_{right_name}",
        "n_matched_items": len(common),
        "left_mean": float(np.mean(left_values)),
        "right_mean": float(np.mean(right_values)),
        "mean_paired_difference": float(np.mean(differences)),
        "ci_low_95_paired_difference": ci_low,
        "ci_high_95_paired_difference": ci_high,
        "pct_items_left_gt_right": float(np.mean(differences > 0)),
        "ci_excludes_zero": bool(ci_low > 0 or ci_high < 0),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", type=Path, required=True)
    parser.add_argument("--same-image-human", type=Path)
    parser.add_argument("--blank", type=Path, required=True)
    parser.add_argument("--shuffled", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-iterations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    scores: dict[str, dict[str, float]] = {
        "real_image_legacy_lexical": load_scores(args.real),
        "blank_image_legacy_lexical": load_scores(args.blank),
        "shuffled_image_legacy_lexical": load_scores(args.shuffled),
    }
    if args.same_image_human is not None:
        scores["same_image_human_positive"] = load_scores(args.same_image_human)
    specs = [
        ("real_image_legacy_lexical", "blank_image_legacy_lexical"),
        ("real_image_legacy_lexical", "shuffled_image_legacy_lexical"),
        ("blank_image_legacy_lexical", "shuffled_image_legacy_lexical"),
    ]
    if "same_image_human_positive" in scores:
        specs.append(("real_image_legacy_lexical", "same_image_human_positive"))
    contrasts = [
        paired_contrast(
            left,
            scores[left],
            right,
            scores[right],
            iterations=args.bootstrap_iterations,
            seed=args.seed + index,
        )
        for index, (left, right) in enumerate(specs)
    ]
    manifest = {
        "metric": VALUE_FIELD,
        "bootstrap_iterations": args.bootstrap_iterations,
        "bootstrap_seed": args.seed,
        "input_counts": {name: len(values) for name, values in scores.items()},
        "inputs": {
            "real_image_legacy_lexical": str(args.real.resolve()),
            "blank_image_legacy_lexical": str(args.blank.resolve()),
            "shuffled_image_legacy_lexical": str(args.shuffled.resolve()),
        },
        "definition_warning": None,
        "contrasts": contrasts,
    }
    if args.same_image_human is not None:
        manifest["inputs"]["same_image_human_positive"] = str(
            args.same_image_human.resolve()
        )
        manifest["definition_warning"] = (
            "The same-image-human run repurposes the pipeline lexical slot. Its "
            "score is stress minus same-image human-positive displacement, not "
            "stress minus lexical displacement. Real-vs-human is therefore a "
            "cross-control comparison, not a pure image ablation."
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "matched_extension_contrasts.csv", contrasts)
    (args.output_dir / "matched_extension_audit.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    lines = [
        "# AAAI Extension Matched Audit",
        "",
        "| contrast | n | paired difference [95% CI] | left > right |",
        "| --- | ---: | ---: | ---: |",
    ]
    if args.same_image_human is not None:
        lines[2:2] = [
            "> **Definition warning:** The same-image-human score is not a lexical-control score.",
            "",
        ]
    for row in contrasts:
        lines.append(
            f"| {row['contrast']} | {row['n_matched_items']} | "
            f"{row['mean_paired_difference']:.8f} "
            f"[{row['ci_low_95_paired_difference']:.8f}, "
            f"{row['ci_high_95_paired_difference']:.8f}] | "
            f"{row['pct_items_left_gt_right']:.4f} |"
        )
    interpretation = (
        "Interpret the first two rows as the multimodal-specificity tests."
    )
    if args.same_image_human is not None:
        interpretation += (
            " The final row asks whether the effect survives a stronger same-image "
            "human-positive control, but it changes the control definition."
        )
    lines.extend(["", interpretation])
    (args.output_dir / "matched_extension_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("AAAI extension matched audit complete.")
    print(f"- output: {args.output_dir.resolve()}")
    for row in contrasts:
        print(
            f"- {row['contrast']}: n={row['n_matched_items']} "
            f"diff={row['mean_paired_difference']:.8f} "
            f"CI=[{row['ci_low_95_paired_difference']:.8f}, "
            f"{row['ci_high_95_paired_difference']:.8f}]"
        )


if __name__ == "__main__":
    main()
