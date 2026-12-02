#!/usr/bin/env python3
"""Audit output-slot and A/B-margin sensitivity of the text controls.

This audit is intentionally cache-only.  It joins the repeated E4 A/B logits
to the fixed-band preserve-anchored item scores, then reports whether the
structural contrast survives when preserve and lexical prompts choose the same
answer slot as the strict-correct stress prompt.  Because both control
candidates are image-supported, this is an output-slot agreement audit rather
than an accuracy evaluation of the controls.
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


CONDITIONS = (
    "structured_stress_original",
    "structured_stress_swapped",
    "preserve_original",
    "preserve_swapped",
    "lexical_original",
    "lexical_swapped",
)
ORDERS = ("original", "swapped")
GROUPS = ("structured_stress", "preserve", "lexical")
SCORE_FIELDS = {
    "original": "preserve_anchor_delta_original",
    "swapped": "preserve_anchor_delta_swapped",
    "balanced": "preserve_anchor_delta_paired_mean",
}


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def finite_float(value: Any) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Expected a finite number, got {value!r}")
    return number


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def bootstrap_mean(
    values: Sequence[float], *, iterations: int, seed: int
) -> tuple[float, float, float]:
    array = np.asarray(values, dtype=np.float64)
    if not len(array):
        return math.nan, math.nan, math.nan
    estimate = float(np.mean(array))
    if len(array) == 1 or iterations <= 0:
        return estimate, estimate, estimate
    rng = np.random.default_rng(seed)
    means = np.empty(iterations, dtype=np.float64)
    for index in range(iterations):
        draw = rng.integers(0, len(array), size=len(array))
        means[index] = float(np.mean(array[draw]))
    low, high = np.quantile(means, (0.025, 0.975))
    return estimate, float(low), float(high)


def average_ranks(values: Sequence[float]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    order = np.argsort(array, kind="mergesort")
    ranks = np.empty(len(array), dtype=np.float64)
    start = 0
    while start < len(array):
        end = start + 1
        while end < len(array) and array[order[end]] == array[order[start]]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1)
        start = end
    return ranks


def correlation(left: Sequence[float], right: Sequence[float], *, rank: bool) -> float:
    x = average_ranks(left) if rank else np.asarray(left, dtype=np.float64)
    y = average_ranks(right) if rank else np.asarray(right, dtype=np.float64)
    if len(x) < 2 or float(np.std(x)) == 0.0 or float(np.std(y)) == 0.0:
        return math.nan
    return float(np.corrcoef(x, y)[0, 1])


def condition_group_order(condition: str) -> tuple[str, str]:
    for order in ORDERS:
        suffix = f"_{order}"
        if condition.endswith(suffix):
            return condition[: -len(suffix)], order
    raise ValueError(f"Unsupported condition name: {condition}")


def load_logits(metadata_path: Path, tolerance: float) -> dict[str, dict[str, dict[str, Any]]]:
    observed: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    meta: dict[tuple[str, str], dict[str, Any]] = {}
    for row in read_jsonl(metadata_path):
        condition = str(row.get("condition_name") or "")
        if condition not in CONDITIONS:
            continue
        subset_id = str(row.get("subset_id") or "")
        if not subset_id:
            raise ValueError("E4 metadata row is missing subset_id")
        logit_a = finite_float(row["logit_A"])
        logit_b = finite_float(row["logit_B"])
        key = (subset_id, condition)
        observed[key].append((logit_a, logit_b))
        meta.setdefault(
            key,
            {
                "model_alias": str(row.get("model_alias") or ""),
                "source": str(row.get("source") or ""),
                "stress_type": str(row.get("stress_type") or ""),
                "behavior_group": str(row.get("behavior_group") or ""),
            },
        )
    output: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for (subset_id, condition), pairs in observed.items():
        logits = np.asarray(pairs, dtype=np.float64)
        spread = np.ptp(logits, axis=0)
        if bool(np.any(spread > tolerance)):
            raise ValueError(
                f"Layer-repeated logits disagree for {subset_id}/{condition}: "
                f"spread={spread.tolist()}"
            )
        logit_a, logit_b = np.mean(logits, axis=0)
        group, order = condition_group_order(condition)
        anchor_margin = float(logit_a - logit_b) if order == "original" else float(logit_b - logit_a)
        output[subset_id][condition] = {
            **meta[(subset_id, condition)],
            "logit_A": float(logit_a),
            "logit_B": float(logit_b),
            "predicted_slot": "A" if logit_a > logit_b else "B" if logit_b > logit_a else "tie",
            "anchor_slot": "A" if order == "original" else "B",
            "anchor_margin": anchor_margin,
            "group": group,
            "order": order,
            "repeated_rows": len(pairs),
        }
    return dict(output)


def load_scores(path: Path) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for row in read_csv(path):
        subset_id = str(row.get("subset_id") or "")
        if not subset_id:
            raise ValueError(f"Score row in {path} is missing subset_id")
        if subset_id in output:
            raise ValueError(f"Duplicate score row for {subset_id}")
        output[subset_id] = {
            **row,
            **{field: finite_float(row[field]) for field in SCORE_FIELDS.values()},
        }
    return output


def build_item_rows(
    logits: dict[str, dict[str, dict[str, Any]]],
    scores: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    complete_ids = {
        subset_id for subset_id, rows in logits.items() if set(rows) == set(CONDITIONS)
    }
    score_ids = set(scores)
    joined_ids = sorted(complete_ids & score_ids)
    if not joined_ids:
        raise ValueError("No complete E4 item joins to the fixed-band score CSV")
    output: list[dict[str, Any]] = []
    for subset_id in joined_ids:
        conditions = logits[subset_id]
        score = scores[subset_id]
        item: dict[str, Any] = {
            "subset_id": subset_id,
            "model_alias": score.get("model_alias", ""),
            "source": score.get("source", ""),
            "stress_type": score.get("stress_type", ""),
            "behavior_group": score.get("behavior_group", ""),
            **{name: score[field] for name, field in SCORE_FIELDS.items()},
        }
        all_controls_match = True
        stress_strict = True
        gaps: list[float] = []
        for order in ORDERS:
            stress = conditions[f"structured_stress_{order}"]
            preserve = conditions[f"preserve_{order}"]
            lexical = conditions[f"lexical_{order}"]
            anchor_slot = stress["anchor_slot"]
            stress_correct = stress["predicted_slot"] == anchor_slot
            controls_match = (
                preserve["predicted_slot"] == stress["predicted_slot"]
                and lexical["predicted_slot"] == stress["predicted_slot"]
                and stress["predicted_slot"] != "tie"
            )
            stress_strict = stress_strict and stress_correct
            all_controls_match = all_controls_match and controls_match
            preserve_gap = abs(stress["anchor_margin"] - preserve["anchor_margin"])
            lexical_gap = abs(stress["anchor_margin"] - lexical["anchor_margin"])
            gaps.extend((preserve_gap, lexical_gap))
            item.update(
                {
                    f"stress_predicted_slot_{order}": stress["predicted_slot"],
                    f"preserve_predicted_slot_{order}": preserve["predicted_slot"],
                    f"lexical_predicted_slot_{order}": lexical["predicted_slot"],
                    f"controls_match_stress_{order}": controls_match,
                    f"stress_anchor_margin_{order}": stress["anchor_margin"],
                    f"preserve_anchor_margin_{order}": preserve["anchor_margin"],
                    f"lexical_anchor_margin_{order}": lexical["anchor_margin"],
                    f"stress_preserve_abs_margin_gap_{order}": preserve_gap,
                    f"stress_lexical_abs_margin_gap_{order}": lexical_gap,
                }
            )
        item["stress_strict_correct_recomputed"] = stress_strict
        item["controls_match_stress_both_orders"] = all_controls_match
        item["max_abs_margin_gap"] = max(gaps)
        item["mean_abs_margin_gap"] = float(np.mean(gaps))
        output.append(item)
    audit = {
        "metadata_complete_items": len(complete_ids),
        "score_items": len(score_ids),
        "joined_items": len(output),
        "missing_score_for_complete_metadata": len(complete_ids - score_ids),
        "missing_complete_metadata_for_score": len(score_ids - complete_ids),
        "stress_strict_correct_recomputed": sum(
            bool(row["stress_strict_correct_recomputed"]) for row in output
        ),
        "controls_match_stress_both_orders": sum(
            bool(row["controls_match_stress_both_orders"]) for row in output
        ),
    }
    return output, audit


def summarize_effect(
    rows: Sequence[dict[str, Any]],
    *,
    cohort: str,
    bootstrap_iterations: int,
    seed: int,
) -> list[dict[str, Any]]:
    output = []
    for index, scope in enumerate(("original", "swapped", "balanced")):
        values = [float(row[scope]) for row in rows]
        estimate, low, high = bootstrap_mean(
            values, iterations=bootstrap_iterations, seed=seed + index
        )
        output.append(
            {
                "cohort": cohort,
                "scope": scope,
                "n_items": len(rows),
                "mean_delta": estimate,
                "ci_low_95": low,
                "ci_high_95": high,
                "fraction_delta_gt_zero": (
                    float(np.mean(np.asarray(values) > 0)) if values else math.nan
                ),
            }
        )
    return output


def quartile_rows(
    rows: Sequence[dict[str, Any]], *, bootstrap_iterations: int, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ordered = sorted(rows, key=lambda row: (float(row["max_abs_margin_gap"]), row["subset_id"]))
    assignments: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    boundaries = np.array_split(np.arange(len(ordered)), 4)
    for quartile_index, indices in enumerate(boundaries, start=1):
        group = [ordered[int(index)] for index in indices]
        for row in group:
            assignments.append(
                {
                    "subset_id": row["subset_id"],
                    "margin_gap_quartile": quartile_index,
                    "max_abs_margin_gap": row["max_abs_margin_gap"],
                }
            )
        effect = summarize_effect(
            group,
            cohort=f"margin_gap_Q{quartile_index}",
            bootstrap_iterations=bootstrap_iterations,
            seed=seed + quartile_index * 10,
        )
        for summary in effect:
            summary["min_max_abs_margin_gap"] = (
                min(float(row["max_abs_margin_gap"]) for row in group) if group else math.nan
            )
            summary["max_max_abs_margin_gap"] = (
                max(float(row["max_abs_margin_gap"]) for row in group) if group else math.nan
            )
        summaries.extend(effect)
    return assignments, summaries


def condition_summary(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for order in ORDERS:
        anchor = "A" if order == "original" else "B"
        for group in GROUPS:
            field = f"{group.replace('structured_stress', 'stress')}_predicted_slot_{order}"
            slots = [str(row[field]) for row in rows]
            output.append(
                {
                    "condition_group": group,
                    "order": order,
                    "n_items": len(slots),
                    "anchor_slot": anchor,
                    "anchor_slot_rate": float(np.mean(np.asarray(slots) == anchor)),
                    "A_rate": float(np.mean(np.asarray(slots) == "A")),
                    "B_rate": float(np.mean(np.asarray(slots) == "B")),
                    "tie_rate": float(np.mean(np.asarray(slots) == "tie")),
                }
            )
    return output


def run(args: argparse.Namespace) -> None:
    logits = load_logits(args.metadata, args.logit_tolerance)
    scores = load_scores(args.item_scores)
    rows, input_audit = build_item_rows(logits, scores)
    strict_rows = [row for row in rows if row["stress_strict_correct_recomputed"]]
    slot_matched_rows = [
        row for row in rows if row["controls_match_stress_both_orders"]
    ]
    strict_slot_matched_rows = [
        row
        for row in strict_rows
        if row["controls_match_stress_both_orders"]
    ]
    if not strict_rows:
        raise ValueError("No item is strict-correct under recomputed E4 A/B logits")
    effect_rows = [
        *summarize_effect(
            rows,
            cohort="e1_generation_strict_correct",
            bootstrap_iterations=args.bootstrap_iterations,
            seed=args.seed,
        ),
        *summarize_effect(
            strict_rows,
            cohort="e4_logit_stress_strict_correct",
            bootstrap_iterations=args.bootstrap_iterations,
            seed=args.seed + 100,
        ),
        *summarize_effect(
            slot_matched_rows,
            cohort="all_six_prompts_same_slot",
            bootstrap_iterations=args.bootstrap_iterations,
            seed=args.seed + 200,
        ),
        *summarize_effect(
            strict_slot_matched_rows,
            cohort="all_six_prompts_anchor_slot",
            bootstrap_iterations=args.bootstrap_iterations,
            seed=args.seed + 300,
        ),
    ]
    quartile_assignments, quartile_effects = quartile_rows(
        strict_rows,
        bootstrap_iterations=args.bootstrap_iterations,
        seed=args.seed + 1000,
    )
    effect_rows.extend(quartile_effects)
    correlations = []
    for index, gap_field in enumerate(("max_abs_margin_gap", "mean_abs_margin_gap")):
        for score_name in ("original", "swapped", "balanced"):
            x = [float(row[gap_field]) for row in strict_rows]
            y = [float(row[score_name]) for row in strict_rows]
            correlations.append(
                {
                    "gap_metric": gap_field,
                    "score_scope": score_name,
                    "cohort": "e4_logit_stress_strict_correct",
                    "n_items": len(strict_rows),
                    "pearson_r": correlation(x, y, rank=False),
                    "spearman_rho": correlation(x, y, rank=True),
                }
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "item_level_label_margin_audit.csv", rows)
    write_csv(args.output_dir / "condition_slot_summary.csv", condition_summary(rows))
    write_csv(args.output_dir / "cohort_effects.csv", effect_rows)
    write_csv(args.output_dir / "margin_gap_quartile_assignments.csv", quartile_assignments)
    write_csv(args.output_dir / "margin_gap_correlations.csv", correlations)
    manifest = {
        "audit_name": "text_control_label_margin_sensitivity_v1",
        "interpretation": (
            "Output-slot agreement audit; preserve and lexical candidates are both "
            "image-supported, so control-slot choices are not scored as accuracy."
        ),
        "metadata": str(args.metadata.resolve()),
        "item_scores": str(args.item_scores.resolve()),
        "bootstrap_iterations": args.bootstrap_iterations,
        "seed": args.seed,
        "logit_tolerance": args.logit_tolerance,
        "input_audit": input_audit,
        "cohort_effects": effect_rows,
        "margin_gap_correlations": correlations,
    }
    (args.output_dir / "text_control_label_margin_audit.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    full_balanced = next(
        row for row in effect_rows
        if row["cohort"] == "e1_generation_strict_correct"
        and row["scope"] == "balanced"
    )
    logit_strict_balanced = next(
        row for row in effect_rows
        if row["cohort"] == "e4_logit_stress_strict_correct"
        and row["scope"] == "balanced"
    )
    matched_balanced = next(
        row for row in effect_rows
        if row["cohort"] == "all_six_prompts_anchor_slot"
        and row["scope"] == "balanced"
    )
    q1_balanced = next(
        row for row in effect_rows
        if row["cohort"] == "margin_gap_Q1" and row["scope"] == "balanced"
    )
    lines = [
        "# Text-Control Label and Margin Sensitivity Audit",
        "",
        (
            "Preserve and lexical candidates are both image-supported. Their output "
            "slots are therefore audited for agreement with the strict-correct stress "
            "choice, not interpreted as independent accuracy labels."
        ),
        "",
        "## Coverage",
        "",
        f"- E1 generation strict-correct items joined to E4 logits: `{len(rows)}`",
        (
            "- stress remains strict-correct under recomputed one-step E4 logits: "
            f"`{len(strict_rows)}` (`{len(strict_rows) / len(rows):.4f}`)"
        ),
        (
            "- all six prompts choose the expected anchor slot: "
            f"`{len(strict_slot_matched_rows)}` "
            f"(`{len(strict_slot_matched_rows) / len(rows):.4f}`)"
        ),
        (
            "The E1/E4 difference is retained as an explicit cohort diagnostic; "
            "generation-based correctness and one-step logit argmax are not assumed "
            "to be identical."
        ),
        "",
        "## Fixed-band structural effect",
        "",
        "| cohort | n | balanced mean [95% CI] | items > 0 |",
        "| --- | ---: | ---: | ---: |",
        (
            f"| E1 generation strict-correct | {full_balanced['n_items']} | "
            f"{full_balanced['mean_delta']:.8f} "
            f"[{full_balanced['ci_low_95']:.8f}, {full_balanced['ci_high_95']:.8f}] | "
            f"{full_balanced['fraction_delta_gt_zero']:.4f} |"
        ),
        (
            f"| E4-logit stress strict-correct | {logit_strict_balanced['n_items']} | "
            f"{logit_strict_balanced['mean_delta']:.8f} "
            f"[{logit_strict_balanced['ci_low_95']:.8f}, "
            f"{logit_strict_balanced['ci_high_95']:.8f}] | "
            f"{logit_strict_balanced['fraction_delta_gt_zero']:.4f} |"
        ),
        (
            f"| all six prompts choose anchor slot | {matched_balanced['n_items']} | "
            f"{matched_balanced['mean_delta']:.8f} "
            f"[{matched_balanced['ci_low_95']:.8f}, {matched_balanced['ci_high_95']:.8f}] | "
            f"{matched_balanced['fraction_delta_gt_zero']:.4f} |"
        ),
        (
            f"| smallest stress--control margin-gap quartile | {q1_balanced['n_items']} | "
            f"{q1_balanced['mean_delta']:.8f} "
            f"[{q1_balanced['ci_low_95']:.8f}, {q1_balanced['ci_high_95']:.8f}] | "
            f"{q1_balanced['fraction_delta_gt_zero']:.4f} |"
        ),
        "",
        "Full per-order, quartile, and correlation tables are saved beside this report.",
        "",
    ]
    (args.output_dir / "text_control_label_margin_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print("Text-control label/margin sensitivity audit complete.")
    print(f"- E1 generation strict-correct joined items: {len(rows)}")
    print(f"- E4-logit stress strict-correct: {len(strict_rows)}")
    print(f"- all six prompts choose anchor slot: {len(strict_slot_matched_rows)}")
    print(
        "- matched balanced effect: "
        f"{matched_balanced['mean_delta']:.8f} "
        f"CI=[{matched_balanced['ci_low_95']:.8f}, "
        f"{matched_balanced['ci_high_95']:.8f}]"
    )
    print(f"- output directory: {args.output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--item-scores", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-iterations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--logit-tolerance", type=float, default=1e-5)
    args = parser.parse_args()
    if args.bootstrap_iterations <= 0:
        parser.error("--bootstrap-iterations must be positive")
    run(args)


if __name__ == "__main__":
    main()
