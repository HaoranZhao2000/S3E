#!/usr/bin/env python3
"""Audit the paper's behavior-matched image controls (Methods, Image Controls).

The E4 metadata repeats prompt-level A/B logits once per extracted layer.  This
script first verifies that those repeated rows agree, then recomputes behavioral
correctness from the logits rather than trusting ``behavior_group``.  Each
primary contrast uses source items that are strict-correct under the two image
inputs being compared; a three-input intersection is reported separately as a
stricter common-cohort sensitivity analysis.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np


VALUE_FIELD = "preserve_anchor_delta_paired_mean"
ORDER_TO_CONDITION = {
    "original": "structured_stress_original",
    "swapped": "structured_stress_swapped",
}
CONDITION_EXPECTED_CHOICE = {
    "structured_stress_original": "A",
    "structured_stress_swapped": "B",
}
IMAGE_CONDITIONS = ("aligned", "blank", "shuffled")


def read_jsonl(path: Path) -> Iterable[tuple[int, dict[str, Any]]]:
    if not path.is_file():
        raise FileNotFoundError(f"Metadata file does not exist: {path}")
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object at {path}:{line_number}")
            yield line_number, row


def finite_float(value: Any, *, field: str, location: str) -> float:
    if value is None or isinstance(value, bool):
        raise ValueError(f"Missing or invalid {field} at {location}")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {field} at {location}: {value!r}") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"Non-finite {field} at {location}: {value!r}")
    return parsed


def resolve_expected_choice(row: dict[str, Any], *, condition: str, location: str) -> str:
    inferred = CONDITION_EXPECTED_CHOICE[condition]
    supplied_value = row.get("expected_choice")
    if supplied_value is None or not str(supplied_value).strip():
        # Released E4 configs predate explicit expected_choice fields.  Exact
        # stress condition names still determine the expected A/B answer.
        return inferred
    supplied = str(supplied_value).strip().upper()
    if supplied not in {"A", "B"}:
        raise ValueError(f"Invalid expected_choice at {location}: {supplied_value!r}")
    if supplied != inferred:
        raise ValueError(
            f"expected_choice conflicts with {condition} at {location}: "
            f"got {supplied}, expected {inferred}"
        )
    return supplied


def load_behavior_from_metadata(path: Path, label: str) -> dict[str, Any]:
    """Return logit-derived order correctness and audit counts for one image input."""

    repeated: dict[tuple[str, str], tuple[float, float, str]] = {}
    signatures: dict[tuple[str, str], dict[str, str]] = {}
    repeat_counts: dict[tuple[str, str], int] = defaultdict(int)
    selected_rows = 0
    ignored_rows = 0

    for line_number, row in read_jsonl(path):
        condition = str(row.get("condition_name") or "")
        if condition not in CONDITION_EXPECTED_CHOICE:
            ignored_rows += 1
            continue
        selected_rows += 1
        location = f"{path}:{line_number}"
        subset_id = str(row.get("subset_id") or "").strip()
        if not subset_id:
            raise ValueError(f"Missing subset_id at {location}")
        expected = resolve_expected_choice(row, condition=condition, location=location)
        logit_a = finite_float(row.get("logit_A"), field="logit_A", location=location)
        logit_b = finite_float(row.get("logit_B"), field="logit_B", location=location)
        key = (subset_id, condition)
        previous = repeated.get(key)
        current = (logit_a, logit_b, expected)
        signature = {
            field: str(row.get(field) or "").strip()
            for field in ("prompt_hash", "caption_A", "caption_B")
        }
        if previous is not None:
            if previous[2] != expected or not (
                math.isclose(previous[0], logit_a, rel_tol=0.0, abs_tol=1e-12)
                and math.isclose(previous[1], logit_b, rel_tol=0.0, abs_tol=1e-12)
            ):
                raise ValueError(
                    "Inconsistent repeated layer rows for "
                    f"{label}/{subset_id}/{condition}: first={previous}, current={current}"
                )
            if signatures[key] != signature:
                raise ValueError(
                    "Inconsistent prompt signature across repeated layer rows for "
                    f"{label}/{subset_id}/{condition}"
                )
        else:
            repeated[key] = current
            signatures[key] = signature
        repeat_counts[key] += 1

    if selected_rows == 0:
        raise ValueError(f"No structured-stress rows found in metadata: {path}")
    seen_conditions = {condition for _, condition in repeated}
    missing_conditions = set(CONDITION_EXPECTED_CHOICE) - seen_conditions
    if missing_conditions:
        raise ValueError(
            f"Metadata {path} is missing required conditions: {sorted(missing_conditions)}"
        )

    by_item: dict[str, dict[str, bool]] = defaultdict(dict)
    margins: dict[str, dict[str, float]] = defaultdict(dict)
    for (subset_id, condition), (logit_a, logit_b, expected) in repeated.items():
        order = "original" if condition == ORDER_TO_CONDITION["original"] else "swapped"
        expected_margin = logit_a - logit_b if expected == "A" else logit_b - logit_a
        margins[subset_id][order] = expected_margin
        # A tie is not a correct forced-choice decision.
        by_item[subset_id][order] = expected_margin > 0.0

    all_ids = set(by_item)
    complete_ids = {
        subset_id
        for subset_id, orders in by_item.items()
        if set(orders) == set(ORDER_TO_CONDITION)
    }
    incomplete_ids = all_ids - complete_ids
    strict_ids = {
        subset_id
        for subset_id in complete_ids
        if by_item[subset_id]["original"] and by_item[subset_id]["swapped"]
    }
    original_correct_ids = {
        subset_id for subset_id in complete_ids if by_item[subset_id]["original"]
    }
    swapped_correct_ids = {
        subset_id for subset_id in complete_ids if by_item[subset_id]["swapped"]
    }
    layer_repeat_values = sorted(set(repeat_counts.values()))

    return {
        "label": label,
        "path": str(path.resolve()),
        "selected_metadata_rows": selected_rows,
        "ignored_metadata_rows": ignored_rows,
        "unique_item_order_rows": len(repeated),
        "layer_repeat_counts_observed": layer_repeat_values,
        "n_items_observed": len(all_ids),
        "n_complete_order_items": len(complete_ids),
        "n_incomplete_order_items": len(incomplete_ids),
        "incomplete_item_ids": sorted(incomplete_ids),
        "n_original_correct": len(original_correct_ids),
        "n_swapped_correct": len(swapped_correct_ids),
        "n_strict_correct": len(strict_ids),
        "original_accuracy_complete_items": len(original_correct_ids) / len(complete_ids)
        if complete_ids
        else math.nan,
        "swapped_accuracy_complete_items": len(swapped_correct_ids) / len(complete_ids)
        if complete_ids
        else math.nan,
        "strict_correct_rate_complete_items": len(strict_ids) / len(complete_ids)
        if complete_ids
        else math.nan,
        "strict_correct_ids": strict_ids,
        "complete_ids": complete_ids,
        "original_correct_ids": original_correct_ids,
        "swapped_correct_ids": swapped_correct_ids,
        "margins": margins,
        "signatures": signatures,
    }


def load_scores(path: Path) -> dict[str, float]:
    if not path.is_file():
        raise FileNotFoundError(f"Score CSV does not exist: {path}")
    scores: dict[str, float] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Score CSV has no header: {path}")
        required = {"subset_id", VALUE_FIELD}
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(f"Score CSV {path} is missing columns: {sorted(missing)}")
        for line_number, row in enumerate(reader, start=2):
            subset_id = str(row.get("subset_id") or "").strip()
            if not subset_id:
                raise ValueError(f"Missing subset_id at {path}:{line_number}")
            if subset_id in scores:
                raise ValueError(f"Duplicate subset_id {subset_id!r} in {path}")
            scores[subset_id] = finite_float(
                row.get(VALUE_FIELD),
                field=VALUE_FIELD,
                location=f"{path}:{line_number}",
            )
    if not scores:
        raise ValueError(f"No scores found in {path}")
    return scores


def bootstrap_mean_ci(
    values: np.ndarray, *, iterations: int, seed: int
) -> tuple[float, float]:
    if iterations <= 0:
        raise ValueError("bootstrap_iterations must be positive")
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or len(values) == 0 or not np.all(np.isfinite(values)):
        raise ValueError("Bootstrap values must be a non-empty finite vector")
    if len(values) == 1:
        value = float(values[0])
        return value, value
    rng = np.random.default_rng(seed)
    means = np.empty(iterations, dtype=np.float64)
    for index in range(iterations):
        sampled = rng.integers(0, len(values), size=len(values))
        means[index] = float(np.mean(values[sampled]))
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def paired_contrast(
    left_label: str,
    left_scores: dict[str, float],
    right_label: str,
    right_scores: dict[str, float],
    matched_ids: Sequence[str],
    *,
    iterations: int,
    seed: int,
) -> dict[str, Any]:
    if not matched_ids:
        raise ValueError("Cannot compute a paired contrast on an empty cohort")
    left = np.asarray([left_scores[subset_id] for subset_id in matched_ids], dtype=np.float64)
    right = np.asarray([right_scores[subset_id] for subset_id in matched_ids], dtype=np.float64)
    differences = left - right
    ci_low, ci_high = bootstrap_mean_ci(
        differences, iterations=iterations, seed=seed
    )
    return {
        "left": left_label,
        "right": right_label,
        "contrast": f"{left_label}_minus_{right_label}",
        "n_matched_items": len(matched_ids),
        "left_mean": float(np.mean(left)),
        "right_mean": float(np.mean(right)),
        "mean_paired_difference": float(np.mean(differences)),
        "ci_low_95_paired_difference": ci_low,
        "ci_high_95_paired_difference": ci_high,
        "pct_items_left_gt_right": float(np.mean(differences > 0)),
        "ci_excludes_zero": bool(ci_low > 0 or ci_high < 0),
    }


def write_csv(path: Path, rows: Sequence[dict[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in fields} for row in rows)


def public_behavior_summary(audit: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in audit.items()
        if key
        not in {
            "strict_correct_ids",
            "complete_ids",
            "original_correct_ids",
            "swapped_correct_ids",
            "margins",
            "signatures",
        }
    }


def run_audit(
    *,
    metadata_paths: dict[str, Path],
    score_paths: dict[str, Path],
    output_dir: Path,
    bootstrap_iterations: int,
    seed: int,
) -> dict[str, Any]:
    if bootstrap_iterations <= 0:
        raise ValueError("bootstrap_iterations must be positive")
    if set(metadata_paths) != set(IMAGE_CONDITIONS):
        raise ValueError(f"metadata_paths must contain exactly {IMAGE_CONDITIONS}")
    if set(score_paths) != set(IMAGE_CONDITIONS):
        raise ValueError(f"score_paths must contain exactly {IMAGE_CONDITIONS}")

    behavior = {
        label: load_behavior_from_metadata(metadata_paths[label], label)
        for label in IMAGE_CONDITIONS
    }
    common_complete_ids = set.intersection(
        *(behavior[label]["complete_ids"] for label in IMAGE_CONDITIONS)
    )
    if not common_complete_ids:
        raise ValueError("No source item has both orders under all three image conditions")
    common_strict_ids = set.intersection(
        *(behavior[label]["strict_correct_ids"] for label in IMAGE_CONDITIONS)
    )
    if not common_strict_ids:
        raise ValueError("No source item is strict-correct under all three image conditions")
    for subset_id in sorted(common_strict_ids):
        for condition in CONDITION_EXPECTED_CHOICE:
            signatures = [
                behavior[label]["signatures"][(subset_id, condition)]
                for label in IMAGE_CONDITIONS
            ]
            for field in ("prompt_hash", "caption_A", "caption_B"):
                values = [signature[field] for signature in signatures]
                if any(values) and (not all(values) or len(set(values)) != 1):
                    raise ValueError(
                        "Image-control prompts are not matched for "
                        f"{subset_id}/{condition}/{field}: {dict(zip(IMAGE_CONDITIONS, values))}"
                    )

    scores = {label: load_scores(score_paths[label]) for label in IMAGE_CONDITIONS}

    contrast_specs = (
        ("aligned", "blank"),
        ("aligned", "shuffled"),
        ("blank", "shuffled"),
    )
    pairwise_cohorts = {
        (left, right): (
            behavior[left]["strict_correct_ids"]
            & behavior[right]["strict_correct_ids"]
        )
        for left, right in contrast_specs
    }
    required_score_cohorts = {
        "three_way": common_strict_ids,
        **{
            f"{left}_and_{right}": cohort
            for (left, right), cohort in pairwise_cohorts.items()
        },
    }
    for cohort_name, cohort_ids in required_score_cohorts.items():
        for label in IMAGE_CONDITIONS:
            if label not in cohort_name and cohort_name != "three_way":
                continue
            missing = sorted(cohort_ids - set(scores[label]))
            if missing:
                raise ValueError(
                    f"Score CSV {label} does not cover {cohort_name} strict cohort; "
                    f"missing_count={len(missing)}, examples={missing[:5]}"
                )

    matched_ids = sorted(common_strict_ids)
    pairwise_contrasts = []
    for index, (left, right) in enumerate(contrast_specs):
        cohort = sorted(pairwise_cohorts[(left, right)])
        if not cohort:
            raise ValueError(f"No pairwise strict-correct items for {left} and {right}")
        row = paired_contrast(
            left,
            scores[left],
            right,
            scores[right],
            cohort,
            iterations=bootstrap_iterations,
            seed=seed + index,
        )
        row["cohort"] = "pairwise_strict_correct"
        pairwise_contrasts.append(row)
    three_way_contrasts = []
    for index, (left, right) in enumerate(contrast_specs):
        row = paired_contrast(
            left,
            scores[left],
            right,
            scores[right],
            matched_ids,
            iterations=bootstrap_iterations,
            seed=seed + 100 + index,
        )
        row["cohort"] = "three_way_strict_correct"
        three_way_contrasts.append(row)
    condition_rows = []
    for label in IMAGE_CONDITIONS:
        row = public_behavior_summary(behavior[label])
        row["n_common_complete_items"] = len(common_complete_ids)
        row["n_original_correct_common"] = len(
            behavior[label]["original_correct_ids"] & common_complete_ids
        )
        row["n_swapped_correct_common"] = len(
            behavior[label]["swapped_correct_ids"] & common_complete_ids
        )
        row["n_strict_correct_common"] = len(
            behavior[label]["strict_correct_ids"] & common_complete_ids
        )
        row["n_strict_correct_in_all_three"] = len(matched_ids)
        condition_rows.append(row)

    aligned_strict_common = (
        behavior["aligned"]["strict_correct_ids"] & common_complete_ids
    )
    manifest = {
        "audit_name": "image_control_matched_behavior_v1",
        "correctness_source": "logit_A/logit_B and expected A/B choice",
        "ties_count_as_correct": False,
        "behavior_group_used_for_correctness": False,
        "required_prompt_conditions": CONDITION_EXPECTED_CHOICE,
        "score_metric": VALUE_FIELD,
        "bootstrap_iterations": bootstrap_iterations,
        "bootstrap_seed": seed,
        "n_three_condition_complete": len(common_complete_ids),
        "n_three_condition_strict_correct": len(matched_ids),
        "retention_vs_aligned_strict": (
            len(matched_ids) / len(aligned_strict_common)
            if aligned_strict_common
            else math.nan
        ),
        "three_condition_strict_correct_ids": matched_ids,
        "behavior": {
            label: public_behavior_summary(behavior[label]) for label in IMAGE_CONDITIONS
        },
        "score_inputs": {
            label: {
                "path": str(score_paths[label].resolve()),
                "n_scores": len(scores[label]),
            }
            for label in IMAGE_CONDITIONS
        },
        "pairwise_strict_contrasts": pairwise_contrasts,
        "three_way_strict_contrasts": three_way_contrasts,
        "contrasts": pairwise_contrasts,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        output_dir / "condition_behavior_summary.csv",
        condition_rows,
        (
            "label",
            "path",
            "selected_metadata_rows",
            "unique_item_order_rows",
            "n_items_observed",
            "n_complete_order_items",
            "n_incomplete_order_items",
            "n_original_correct",
            "n_swapped_correct",
            "n_strict_correct",
            "strict_correct_rate_complete_items",
            "n_common_complete_items",
            "n_original_correct_common",
            "n_swapped_correct_common",
            "n_strict_correct_common",
            "n_strict_correct_in_all_three",
        ),
    )
    write_csv(
        output_dir / "matched_behavior_contrasts.csv",
        pairwise_contrasts,
        tuple(pairwise_contrasts[0]),
    )
    write_csv(
        output_dir / "three_way_matched_behavior_contrasts.csv",
        three_way_contrasts,
        tuple(three_way_contrasts[0]),
    )
    write_csv(
        output_dir / "matched_strict_correct_ids.csv",
        [{"subset_id": subset_id} for subset_id in matched_ids],
        ("subset_id",),
    )
    (output_dir / "matched_behavior_audit.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    lines = [
        "# Image-Control Matched-Behavior Audit",
        "",
        (
            "Correctness is recomputed from E4 A/B logits; cached behavior-group "
            "labels are not used. Each primary contrast requires the expected "
            "choice to win in both option orders under the two image inputs being "
            "compared. A stricter three-input intersection is reported separately."
        ),
        "",
        "## Behavior cohort",
        "",
        "| image input | common tested | original correct | swapped correct | strict correct |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in condition_rows:
        lines.append(
            f"| {row['label']} | {row['n_common_complete_items']} | "
            f"{row['n_original_correct_common']} | {row['n_swapped_correct_common']} | "
            f"{row['n_strict_correct_common']} |"
        )
    lines.extend(
        [
            "",
            f"- strict-correct under all three image inputs: **{len(matched_ids)}**",
            (
                "- retained from aligned-image strict-correct cohort: "
                f"**{manifest['retention_vs_aligned_strict']:.4f}**"
            ),
            "",
            "## Preserve-anchored contrasts on pairwise behavior-matched cohorts",
            "",
            "| contrast | n | paired difference [95% CI] | left > right |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for row in pairwise_contrasts:
        lines.append(
            f"| {row['contrast']} | {row['n_matched_items']} | "
            f"{row['mean_paired_difference']:.8f} "
            f"[{row['ci_low_95_paired_difference']:.8f}, "
            f"{row['ci_high_95_paired_difference']:.8f}] | "
            f"{row['pct_items_left_gt_right']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Three-way common-cohort sensitivity",
            "",
            "| contrast | n | paired difference [95% CI] | left > right |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for row in three_way_contrasts:
        lines.append(
            f"| {row['contrast']} | {row['n_matched_items']} | "
            f"{row['mean_paired_difference']:.8f} "
            f"[{row['ci_low_95_paired_difference']:.8f}, "
            f"{row['ci_high_95_paired_difference']:.8f}] | "
            f"{row['pct_items_left_gt_right']:.4f} |"
        )
    (output_dir / "matched_behavior_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aligned-metadata", type=Path, required=True)
    parser.add_argument("--blank-metadata", type=Path, required=True)
    parser.add_argument("--shuffled-metadata", type=Path, required=True)
    parser.add_argument(
        "--aligned-scores", "--aligned-score-csv", dest="aligned_scores",
        type=Path, required=True,
    )
    parser.add_argument(
        "--blank-scores", "--blank-score-csv", dest="blank_scores",
        type=Path, required=True,
    )
    parser.add_argument(
        "--shuffled-scores", "--shuffled-score-csv", dest="shuffled_scores",
        type=Path, required=True,
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-iterations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = run_audit(
        metadata_paths={
            "aligned": args.aligned_metadata,
            "blank": args.blank_metadata,
            "shuffled": args.shuffled_metadata,
        },
        score_paths={
            "aligned": args.aligned_scores,
            "blank": args.blank_scores,
            "shuffled": args.shuffled_scores,
        },
        output_dir=args.output_dir,
        bootstrap_iterations=args.bootstrap_iterations,
        seed=args.seed,
    )
    print("Image-control matched-behavior audit complete.")
    print(f"- output: {args.output_dir.resolve()}")
    print(
        "- strict-correct under aligned, blank, and shuffled images: "
        f"{manifest['n_three_condition_strict_correct']}"
    )
    for row in manifest["pairwise_strict_contrasts"]:
        print(
            f"- pairwise strict {row['contrast']}: n={row['n_matched_items']} "
            f"diff={row['mean_paired_difference']:.8f} "
            f"CI=[{row['ci_low_95_paired_difference']:.8f}, "
            f"{row['ci_high_95_paired_difference']:.8f}]"
        )


if __name__ == "__main__":
    main()
