#!/usr/bin/env python3
"""Export within-model calibration statistics from completed S3E artifacts.

This script is read-only with respect to experiment outputs. It accepts the
item-level preserve-anchor CSV and/or held-out intervention JSONL produced by
the public pipeline, then writes a compact CSV, JSON audit, and Markdown report.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Callable, Iterable

import numpy as np


STRUCTURAL_FIELDS = (
    "stress_original_distance_to_preserve",
    "lexical_original_distance_to_preserve",
    "preserve_anchor_delta_original",
    "stress_swapped_distance_to_preserve",
    "lexical_swapped_distance_to_preserve",
    "preserve_anchor_delta_swapped",
)


def parse_labeled_path(value: str) -> tuple[str, Path]:
    label, separator, raw_path = value.partition("=")
    if not separator or not label.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("Expected LABEL=/absolute/or/relative/path")
    return label.strip(), Path(raw_path).expanduser()


def finite_float(value: object) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def paired_dz(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 2:
        return float("nan")
    standard_deviation = float(np.std(values, ddof=1))
    if standard_deviation == 0:
        return float("inf") if float(np.mean(values)) > 0 else 0.0
    return float(np.mean(values) / standard_deviation)


def bootstrap_ci(
    size: int,
    statistic: Callable[[np.ndarray], float],
    *,
    iterations: int,
    seed: int,
) -> tuple[float, float]:
    if size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    estimates = np.empty(iterations, dtype=np.float64)
    for index in range(iterations):
        estimates[index] = statistic(rng.integers(0, size, size=size))
    return float(np.quantile(estimates, 0.025)), float(np.quantile(estimates, 0.975))


def metric_row(
    *,
    analysis: str,
    label: str,
    metric: str,
    n_items: int,
    estimate: float,
    ci: tuple[float, float] | None = None,
    note: str = "",
) -> dict[str, object]:
    low, high = ci if ci is not None else (None, None)
    return {
        "analysis": analysis,
        "label": label,
        "metric": metric,
        "n_items": n_items,
        "estimate": estimate,
        "ci_low_95": low,
        "ci_high_95": high,
        "note": note,
    }


def structural_metrics(
    label: str,
    path: Path,
    *,
    bootstrap_iterations: int,
    seed: int,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No structural rows in {path}")
    missing = [field for field in STRUCTURAL_FIELDS if field not in rows[0]]
    if missing:
        raise ValueError(f"{path} is missing structural fields: {missing}")

    complete: list[list[float]] = []
    for row in rows:
        values = [finite_float(row.get(field)) for field in STRUCTURAL_FIELDS]
        if all(value is not None for value in values):
            complete.append([float(value) for value in values])
    if not complete:
        raise ValueError(f"No complete structural rows in {path}")

    matrix = np.asarray(complete, dtype=np.float64)
    stress = 0.5 * (matrix[:, 0] + matrix[:, 3])
    lexical = 0.5 * (matrix[:, 1] + matrix[:, 4])
    delta = 0.5 * (matrix[:, 2] + matrix[:, 5])
    n_items = len(delta)

    def mean_ci(values: np.ndarray, offset: int) -> tuple[float, float]:
        return bootstrap_ci(
            len(values),
            lambda indices: float(np.mean(values[indices])),
            iterations=bootstrap_iterations,
            seed=seed + offset,
        )

    dz_ci = bootstrap_ci(
        n_items,
        lambda indices: paired_dz(delta[indices]),
        iterations=bootstrap_iterations,
        seed=seed + 3,
    )
    relative = float(np.mean(delta) / np.mean(lexical)) if float(np.mean(lexical)) != 0 else float("nan")
    relative_ci = bootstrap_ci(
        n_items,
        lambda indices: (
            float(np.mean(delta[indices]) / np.mean(lexical[indices]))
            if float(np.mean(lexical[indices])) != 0
            else float("nan")
        ),
        iterations=bootstrap_iterations,
        seed=seed + 4,
    )

    output = [
        metric_row(
            analysis="structural",
            label=label,
            metric="mean_stress_distance_to_preserve",
            n_items=n_items,
            estimate=float(np.mean(stress)),
            ci=mean_ci(stress, 0),
        ),
        metric_row(
            analysis="structural",
            label=label,
            metric="mean_lexical_distance_to_preserve",
            n_items=n_items,
            estimate=float(np.mean(lexical)),
            ci=mean_ci(lexical, 1),
        ),
        metric_row(
            analysis="structural",
            label=label,
            metric="mean_preserve_anchor_delta",
            n_items=n_items,
            estimate=float(np.mean(delta)),
            ci=mean_ci(delta, 2),
        ),
        metric_row(
            analysis="structural",
            label=label,
            metric="paired_cohens_dz",
            n_items=n_items,
            estimate=paired_dz(delta),
            ci=dz_ci,
            note="mean paired delta divided by sample SD of paired deltas",
        ),
        metric_row(
            analysis="structural",
            label=label,
            metric="relative_excess_over_lexical_distance",
            n_items=n_items,
            estimate=relative,
            ci=relative_ci,
            note="mean delta divided by mean lexical-to-preserve distance",
        ),
        metric_row(
            analysis="structural",
            label=label,
            metric="fraction_items_delta_gt_zero",
            n_items=n_items,
            estimate=float(np.mean(delta > 0)),
        ),
    ]
    audit = {
        "path": str(path.resolve()),
        "input_rows": len(rows),
        "complete_rows": n_items,
        "bootstrap_iterations": bootstrap_iterations,
        "seed": seed,
    }
    return output, audit


def load_jsonl(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            rows.append(value)
    return rows


def intervention_item_values(
    rows: Iterable[dict[str, object]], alpha: float
) -> dict[str, dict[str, dict[str, float]]]:
    grouped: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        row_alpha = finite_float(row.get("alpha"))
        if row_alpha is None or not math.isclose(row_alpha, alpha):
            continue
        direction = str(row.get("direction_type") or "")
        subset_id = str(row.get("subset_id") or "")
        baseline = finite_float(row.get("baseline_expected_margin"))
        delta = finite_float(row.get("delta_expected_margin"))
        if not direction or not subset_id or baseline is None or delta is None:
            continue
        key = (direction, subset_id)
        grouped[key]["baseline"].append(baseline)
        grouped[key]["damage"].append(-delta)
        flipped = row.get("changed_choice", row.get("choice_flipped", False))
        grouped[key]["flipped"].append(float(bool(flipped)))

    output: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    for (direction, subset_id), fields in grouped.items():
        output[direction][subset_id] = {
            field: float(np.mean(values)) for field, values in fields.items()
        }
    return dict(output)


def intervention_metrics(
    label: str,
    path: Path,
    *,
    alpha: float,
    bootstrap_iterations: int,
    seed: int,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    rows = load_jsonl(path)
    values = intervention_item_values(rows, alpha)
    stress = values.get("stress_pc1", {})
    if not stress:
        raise ValueError(f"No stress_pc1 rows at alpha={alpha} in {path}")
    stress_ids = sorted(stress)
    baseline = np.asarray([stress[item]["baseline"] for item in stress_ids], dtype=np.float64)
    damage = np.asarray([stress[item]["damage"] for item in stress_ids], dtype=np.float64)
    flipped = np.asarray([stress[item]["flipped"] for item in stress_ids], dtype=np.float64)
    valid_relative = baseline > 1e-12
    relative_damage = damage[valid_relative] / baseline[valid_relative]

    def mean_row(metric: str, data: np.ndarray, offset: int, note: str = "") -> dict[str, object]:
        ci = bootstrap_ci(
            len(data),
            lambda indices: float(np.mean(data[indices])),
            iterations=bootstrap_iterations,
            seed=seed + offset,
        )
        return metric_row(
            analysis="intervention",
            label=label,
            metric=metric,
            n_items=len(data),
            estimate=float(np.mean(data)),
            ci=ci,
            note=note,
        )

    output = [
        mean_row("mean_baseline_correct_margin", baseline, 0),
        mean_row("mean_stress_direction_margin_damage", damage, 1),
        mean_row(
            "mean_relative_margin_damage",
            relative_damage,
            2,
            note="item damage divided by its positive baseline correct margin",
        ),
        mean_row("stress_direction_choice_flip_rate", flipped, 3),
    ]

    for offset, control in enumerate(("random", "preserve_pc1", "lexical_pc1"), start=10):
        control_values = values.get(control, {})
        common = sorted(set(stress) & set(control_values))
        if not common:
            continue
        excess = np.asarray(
            [stress[item]["damage"] - control_values[item]["damage"] for item in common],
            dtype=np.float64,
        )
        ci = bootstrap_ci(
            len(excess),
            lambda indices: float(np.mean(excess[indices])),
            iterations=bootstrap_iterations,
            seed=seed + offset,
        )
        output.append(
            metric_row(
                analysis="intervention",
                label=label,
                metric=f"stress_minus_{control}_damage_paired_dz",
                n_items=len(excess),
                estimate=paired_dz(excess),
                ci=bootstrap_ci(
                    len(excess),
                    lambda indices: paired_dz(excess[indices]),
                    iterations=bootstrap_iterations,
                    seed=seed + offset + 100,
                ),
            )
        )
        output.append(
            metric_row(
                analysis="intervention",
                label=label,
                metric=f"mean_stress_minus_{control}_damage",
                n_items=len(excess),
                estimate=float(np.mean(excess)),
                ci=ci,
            )
        )

    audit = {
        "path": str(path.resolve()),
        "input_rows": len(rows),
        "alpha": alpha,
        "stress_items": len(stress_ids),
        "positive_baseline_items": int(np.sum(valid_relative)),
        "bootstrap_iterations": bootstrap_iterations,
        "seed": seed,
    }
    return output, audit


def write_outputs(
    output_dir: Path,
    rows: list[dict[str, object]],
    audits: dict[str, dict[str, object]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fields = (
        "analysis",
        "label",
        "metric",
        "n_items",
        "estimate",
        "ci_low_95",
        "ci_high_95",
        "note",
    )
    with (output_dir / "effect_size_calibration.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "effect_size_calibration.json").write_text(
        json.dumps({"metrics": rows, "audits": audits}, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    lines = [
        "# Effect-Size Calibration",
        "",
        "> All statistics are within-model. Raw hidden-state and logit scales are not compared across architectures.",
        "",
        "| analysis | label | metric | n | estimate | 95% CI |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for row in rows:
        low, high = row["ci_low_95"], row["ci_high_95"]
        interval = (
            f"[{float(low):.6g}, {float(high):.6g}]"
            if low is not None and high is not None
            else "--"
        )
        lines.append(
            f"| {row['analysis']} | {row['label']} | {row['metric']} | "
            f"{row['n_items']} | {float(row['estimate']):.6g} | {interval} |"
        )
    lines.extend(["", "## Input audit", "", "```json", json.dumps(audits, indent=2), "```", ""])
    (output_dir / "effect_size_calibration_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--structural",
        action="append",
        default=[],
        type=parse_labeled_path,
        metavar="LABEL=CSV",
    )
    parser.add_argument(
        "--intervention",
        action="append",
        default=[],
        type=parse_labeled_path,
        metavar="LABEL=JSONL",
    )
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--bootstrap-iterations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not args.structural and not args.intervention:
        parser.error("Provide at least one --structural or --intervention input")

    output_rows: list[dict[str, object]] = []
    audits: dict[str, dict[str, object]] = {}
    for index, (label, path) in enumerate(args.structural):
        rows, audit = structural_metrics(
            label,
            path,
            bootstrap_iterations=args.bootstrap_iterations,
            seed=args.seed + index * 10_000,
        )
        output_rows.extend(rows)
        audits[f"structural:{label}"] = audit
    for index, (label, path) in enumerate(args.intervention):
        rows, audit = intervention_metrics(
            label,
            path,
            alpha=args.alpha,
            bootstrap_iterations=args.bootstrap_iterations,
            seed=args.seed + 100_000 + index * 10_000,
        )
        output_rows.extend(rows)
        audits[f"intervention:{label}"] = audit
    write_outputs(args.output_dir, output_rows, audits)
    print(f"Effect-size calibration complete: {args.output_dir}")


if __name__ == "__main__":
    main()
