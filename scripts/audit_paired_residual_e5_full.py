#!/usr/bin/env python3
"""Audit paired-residual E5 outputs for the paper's functional result (Eq. 5).

The script reports overall and option-order-specific dose response, held-out
control contrasts, image-cluster bootstrap intervals, stress-type breakdowns,
baseline-relative damage, and choice flips. Repeated random directions and
option orders are averaged within source item before source-item inference.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np


DIRECTIONS = ("stress_pc1", "preserve_pc1", "lexical_pc1", "random")
CONTROLS = ("random", "preserve_pc1", "lexical_pc1")
ENERGY_MATCHED_CONTROLS = (
    "random_energy_matched",
    "preserve_pc1_energy_matched",
    "lexical_pc1_energy_matched",
)
ORDERS = ("overall", "original", "swapped")


def finite_float(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            rows.append(value)
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def row_order(row: dict[str, Any]) -> str | None:
    condition = str(row.get("condition_name", ""))
    for order in ("original", "swapped"):
        if condition.endswith(f"_{order}"):
            return order
    return None


def weighted_mean(values: np.ndarray, weights: np.ndarray | None = None) -> float:
    values = np.asarray(values, dtype=np.float64)
    if weights is None:
        return float(np.mean(values))
    weights = np.asarray(weights, dtype=np.float64)
    return float(np.sum(values * weights) / np.sum(weights))


def weighted_fraction(values: np.ndarray, weights: np.ndarray | None = None) -> float:
    return weighted_mean(values.astype(np.float64), weights)


def paired_dz(values: np.ndarray, weights: np.ndarray | None = None) -> float:
    values = np.asarray(values, dtype=np.float64)
    if weights is None:
        if len(values) < 2:
            return float("nan")
        mean = float(np.mean(values))
        variance = float(np.var(values, ddof=1))
    else:
        weights = np.asarray(weights, dtype=np.float64)
        total = float(np.sum(weights))
        if total <= 1:
            return float("nan")
        mean = float(np.sum(weights * values) / total)
        variance = float(np.sum(weights * (values - mean) ** 2) / (total - 1))
    sd = math.sqrt(max(variance, 0.0))
    if sd == 0:
        return float("inf") if mean > 0 else 0.0
    return mean / sd


def bootstrap(
    values: np.ndarray,
    statistic: Callable[[np.ndarray, np.ndarray | None], float],
    *,
    iterations: int,
    seed: int,
    clusters: np.ndarray | None = None,
) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    estimates = np.empty(iterations, dtype=np.float64)
    if clusters is None:
        for index in range(iterations):
            draw = rng.integers(0, len(values), size=len(values))
            estimates[index] = statistic(values[draw], None)
    else:
        clusters = np.asarray(clusters, dtype=object)
        unique, inverse = np.unique(clusters, return_inverse=True)
        for index in range(iterations):
            draw = rng.integers(0, len(unique), size=len(unique))
            cluster_counts = np.bincount(draw, minlength=len(unique))
            estimates[index] = statistic(
                values, cluster_counts[inverse].astype(np.float64)
            )
    return (
        statistic(values, None),
        float(np.quantile(estimates, 0.025)),
        float(np.quantile(estimates, 0.975)),
    )


def filter_scope(
    rows: Iterable[dict[str, Any]],
    *,
    alpha: float,
    order: str,
    stress_type: str | None = None,
) -> list[dict[str, Any]]:
    output = []
    for row in rows:
        if float(row.get("alpha", -1)) != float(alpha):
            continue
        if order != "overall" and row_order(row) != order:
            continue
        if stress_type is not None and str(row.get("stress_type")) != stress_type:
            continue
        output.append(row)
    return output


def item_maps(
    rows: Iterable[dict[str, Any]],
    *,
    directions: Iterable[str] = DIRECTIONS,
    value_field: str = "delta_expected_margin",
) -> tuple[dict[str, dict[str, float]], dict[str, str]]:
    allowed = set(directions)
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    images: dict[str, str] = {}
    for row in rows:
        direction = str(row.get("direction_type"))
        value = finite_float(row.get(value_field))
        if direction not in allowed or value is None:
            continue
        subset_id = str(row["subset_id"])
        grouped[(direction, subset_id)].append(value)
        image_id = str(row.get("image_id", ""))
        if image_id:
            previous = images.setdefault(subset_id, image_id)
            if previous != image_id:
                raise ValueError(f"Multiple image IDs for {subset_id}")
    output: dict[str, dict[str, float]] = defaultdict(dict)
    for (direction, subset_id), values in grouped.items():
        output[direction][subset_id] = float(np.mean(values))
    return dict(output), images


def infer_energy_matched_scope(
    rows: list[dict[str, Any]],
    *,
    order: str,
    alpha: float,
    iterations: int,
    seed: int,
) -> tuple[list[dict[str, Any]], str]:
    directions = ("stress_pc1", *ENERGY_MATCHED_CONTROLS)
    values, images = item_maps(rows, directions=directions)
    removed, _ = item_maps(
        rows,
        directions=directions,
        value_field="removed_vector_norm",
    )
    stress = values.get("stress_pc1", {})
    stress_removed = removed.get("stress_pc1", {})
    output: list[dict[str, Any]] = []
    ci_pass = True
    for offset, control in enumerate(ENERGY_MATCHED_CONTROLS):
        control_values = values.get(control, {})
        control_removed = removed.get(control, {})
        ids = sorted(
            set(stress)
            & set(control_values)
            & set(stress_removed)
            & set(control_removed)
        )
        excess = np.asarray(
            [(-stress[item]) - (-control_values[item]) for item in ids],
            dtype=np.float64,
        )
        removed_difference = np.asarray(
            [stress_removed[item] - control_removed[item] for item in ids],
            dtype=np.float64,
        )
        clusters = np.asarray([images[item] for item in ids], dtype=object)
        estimate, item_low, item_high = bootstrap(
            excess,
            weighted_mean,
            iterations=iterations,
            seed=seed + offset,
        )
        _, cluster_low, cluster_high = bootstrap(
            excess,
            weighted_mean,
            iterations=iterations,
            seed=seed + 10_000 + offset,
            clusters=clusters,
        )
        ci_pass = ci_pass and bool(ids) and cluster_low > 0
        output.append(
            {
                "evaluation_order": order,
                "alpha": alpha,
                "control_direction": control,
                "n_source_items": len(ids),
                "n_image_clusters": len(set(clusters.tolist())),
                "stress_minus_control_damage": estimate,
                "item_ci_low_95": item_low,
                "item_ci_high_95": item_high,
                "image_cluster_ci_low_95": cluster_low,
                "image_cluster_ci_high_95": cluster_high,
                "paired_cohens_dz": paired_dz(excess),
                "fraction_items_stress_more_damaging": (
                    float(np.mean(excess > 0)) if len(excess) else None
                ),
                "mean_stress_minus_control_removed_norm": (
                    float(np.mean(removed_difference))
                    if len(removed_difference)
                    else None
                ),
                "max_abs_stress_minus_control_removed_norm": (
                    float(np.max(np.abs(removed_difference)))
                    if len(removed_difference)
                    else None
                ),
            }
        )
    if alpha == 0:
        status = "NOOP"
    else:
        status = "PASS" if ci_pass else "FAIL"
    return output, status


def intervention_energy_rows(
    rows: list[dict[str, Any]],
    *,
    iterations: int,
    seed: int,
) -> list[dict[str, Any]]:
    directions = (*DIRECTIONS, *ENERGY_MATCHED_CONTROLS)
    output: list[dict[str, Any]] = []
    alphas = sorted({float(row["alpha"]) for row in rows})
    for order_index, order in enumerate(ORDERS):
        for alpha_index, alpha in enumerate(alphas):
            selected = filter_scope(rows, alpha=alpha, order=order)
            values, images = item_maps(
                selected,
                directions=directions,
                value_field="removed_vector_norm",
            )
            relative_values, _ = item_maps(
                selected,
                directions=directions,
                value_field="relative_removed_vector_norm",
            )
            for direction_index, direction in enumerate(directions):
                mapping = values.get(direction, {})
                ids = sorted(mapping)
                if not ids:
                    continue
                removed = np.asarray(
                    [mapping[item] for item in ids], dtype=np.float64
                )
                relative = np.asarray(
                    [
                        relative_values.get(direction, {}).get(
                            item, float("nan")
                        )
                        for item in ids
                    ],
                    dtype=np.float64,
                )
                clusters = np.asarray(
                    [images[item] for item in ids], dtype=object
                )
                estimate, cluster_low, cluster_high = bootstrap(
                    removed,
                    weighted_mean,
                    iterations=iterations,
                    seed=(
                        seed
                        + order_index * 10_000
                        + alpha_index * 100
                        + direction_index
                    ),
                    clusters=clusters,
                )
                output.append(
                    {
                        "evaluation_order": order,
                        "alpha": alpha,
                        "direction_type": direction,
                        "n_source_items": len(ids),
                        "n_image_clusters": len(set(clusters.tolist())),
                        "mean_removed_vector_norm": estimate,
                        "median_removed_vector_norm": float(
                            np.median(removed)
                        ),
                        "max_removed_vector_norm": float(np.max(removed)),
                        "mean_removed_norm_cluster_ci_low_95": cluster_low,
                        "mean_removed_norm_cluster_ci_high_95": cluster_high,
                        "mean_relative_removed_vector_norm": (
                            float(np.nanmean(relative))
                            if np.any(np.isfinite(relative))
                            else None
                        ),
                        "median_relative_removed_vector_norm": (
                            float(np.nanmedian(relative))
                            if np.any(np.isfinite(relative))
                            else None
                        ),
                        "max_relative_removed_vector_norm": (
                            float(np.nanmax(relative))
                            if np.any(np.isfinite(relative))
                            else None
                        ),
                    }
                )
    return output


def infer_scope(
    rows: list[dict[str, Any]],
    *,
    scope: str,
    group: str,
    order: str,
    alpha: float,
    iterations: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    values, images = item_maps(rows)
    effects: list[dict[str, Any]] = []
    for offset, direction in enumerate(DIRECTIONS):
        mapping = values.get(direction, {})
        ids = sorted(mapping)
        damage = np.asarray([-mapping[item] for item in ids], dtype=np.float64)
        clusters = np.asarray([images[item] for item in ids], dtype=object)
        estimate, item_low, item_high = bootstrap(
            damage, weighted_mean, iterations=iterations, seed=seed + offset
        )
        _, cluster_low, cluster_high = bootstrap(
            damage,
            weighted_mean,
            iterations=iterations,
            seed=seed + 100_000 + offset,
            clusters=clusters,
        )
        effects.append(
            {
                "scope": scope,
                "group": group,
                "evaluation_order": order,
                "alpha": alpha,
                "direction_type": direction,
                "n_source_items": len(ids),
                "n_image_clusters": len(set(clusters.tolist())),
                "mean_margin_damage": estimate,
                "item_ci_low_95": item_low,
                "item_ci_high_95": item_high,
                "image_cluster_ci_low_95": cluster_low,
                "image_cluster_ci_high_95": cluster_high,
            }
        )

    stress = values.get("stress_pc1", {})
    contrasts: list[dict[str, Any]] = []
    ci_pass = True
    for offset, control in enumerate(CONTROLS, start=20):
        control_map = values.get(control, {})
        ids = sorted(set(stress) & set(control_map))
        excess = np.asarray(
            [(-stress[item]) - (-control_map[item]) for item in ids],
            dtype=np.float64,
        )
        clusters = np.asarray([images[item] for item in ids], dtype=object)
        estimate, item_low, item_high = bootstrap(
            excess, weighted_mean, iterations=iterations, seed=seed + offset
        )
        _, cluster_low, cluster_high = bootstrap(
            excess,
            weighted_mean,
            iterations=iterations,
            seed=seed + 100_000 + offset,
            clusters=clusters,
        )
        if len(excess) > 1 and float(np.std(excess, ddof=1)) == 0.0:
            dz = dz_low = dz_high = paired_dz(excess)
        else:
            dz, dz_low, dz_high = bootstrap(
                excess,
                paired_dz,
                iterations=iterations,
                seed=seed + 200_000 + offset,
            )
        ci_pass = ci_pass and bool(len(ids)) and cluster_low > 0
        contrasts.append(
            {
                "scope": scope,
                "group": group,
                "evaluation_order": order,
                "alpha": alpha,
                "control_direction": control,
                "n_source_items": len(ids),
                "n_image_clusters": len(set(clusters.tolist())),
                "stress_minus_control_damage": estimate,
                "item_ci_low_95": item_low,
                "item_ci_high_95": item_high,
                "image_cluster_ci_low_95": cluster_low,
                "image_cluster_ci_high_95": cluster_high,
                "paired_cohens_dz": dz,
                "paired_dz_ci_low_95": dz_low,
                "paired_dz_ci_high_95": dz_high,
                "fraction_items_stress_more_damaging": (
                    float(np.mean(excess > 0)) if len(excess) else None
                ),
            }
        )
    stress_effect = next(
        row for row in effects if row["direction_type"] == "stress_pc1"
    )
    if alpha == 0:
        status = "NOOP"
    else:
        status = (
            "PASS"
            if ci_pass and stress_effect["image_cluster_ci_low_95"] > 0
            else "FAIL"
        )
    return effects, contrasts, status


def calibration_rows(
    rows: list[dict[str, Any]],
    *,
    alpha: float,
    iterations: int,
    seed: int,
) -> list[dict[str, Any]]:
    output = []
    for order_index, order in enumerate(ORDERS):
        selected = [
            row
            for row in filter_scope(rows, alpha=alpha, order=order)
            if str(row.get("direction_type")) == "stress_pc1"
        ]
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in selected:
            grouped[str(row["subset_id"])].append(row)
        ids = sorted(grouped)
        baseline = np.asarray(
            [
                np.mean(
                    [
                        float(row["baseline_expected_margin"])
                        for row in grouped[item]
                        if finite_float(row.get("baseline_expected_margin"))
                        is not None
                    ]
                )
                for item in ids
            ],
            dtype=np.float64,
        )
        damage = np.asarray(
            [
                -np.mean(
                    [
                        float(row["delta_expected_margin"])
                        for row in grouped[item]
                        if finite_float(row.get("delta_expected_margin")) is not None
                    ]
                )
                for item in ids
            ],
            dtype=np.float64,
        )
        clusters = np.asarray(
            [str(grouped[item][0].get("image_id", "")) for item in ids],
            dtype=object,
        )
        positive = baseline > 0
        relative = damage[positive] / baseline[positive]
        _, relative_low, relative_high = bootstrap(
            relative,
            weighted_mean,
            iterations=iterations,
            seed=seed + order_index,
            clusters=clusters[positive],
        )
        trials = selected
        flip_values = np.asarray(
            [bool(row.get("changed_choice")) for row in trials], dtype=np.float64
        )
        flip_clusters = np.asarray(
            [str(row.get("image_id", "")) for row in trials], dtype=object
        )
        flip, flip_low, flip_high = bootstrap(
            flip_values,
            weighted_fraction,
            iterations=iterations,
            seed=seed + 100 + order_index,
            clusters=flip_clusters,
        )
        output.append(
            {
                "evaluation_order": order,
                "n_source_items": len(ids),
                "n_positive_baseline_items": int(np.sum(positive)),
                "mean_baseline_expected_margin": float(np.mean(baseline)),
                "mean_stress_margin_damage": float(np.mean(damage)),
                "ratio_of_mean_damage_to_mean_baseline": (
                    float(np.mean(damage) / np.mean(baseline))
                    if float(np.mean(baseline)) != 0
                    else None
                ),
                "mean_item_relative_damage_positive_baselines": float(
                    np.mean(relative)
                ),
                "relative_damage_image_cluster_ci_low_95": relative_low,
                "relative_damage_image_cluster_ci_high_95": relative_high,
                "n_item_order_trials": len(trials),
                "choice_flip_rate": flip,
                "choice_flip_image_cluster_ci_low_95": flip_low,
                "choice_flip_image_cluster_ci_high_95": flip_high,
            }
        )
    return output


def markdown_table(headers: list[str], rows: Iterable[Iterable[object]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        values = []
        for value in row:
            if isinstance(value, float):
                values.append(f"{value:.5f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return lines


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-iterations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_jsonl(args.input)
    designs = {str(row.get("intervention_design", "")) for row in rows}
    projection_centers = {str(row.get("projection_center", "")) for row in rows}
    alphas = sorted({float(row["alpha"]) for row in rows})
    stress_types = sorted({str(row["stress_type"]) for row in rows})
    expected_design = {
        "source_item_heldout_paired_residual_lexical_centered_projection_v1",
        (
            "image_grouped_heldout_paired_residual_lexical_centered_"
            "projection_energy_matched_v2"
        ),
        "",
    }
    if not designs <= expected_design:
        raise ValueError(f"Unexpected intervention designs: {sorted(designs)}")
    if not all(
        center.startswith("discovery_lexical_centroid_")
        for center in projection_centers
        if center
    ):
        raise ValueError(f"Unexpected projection centers: {sorted(projection_centers)}")

    effects: list[dict[str, Any]] = []
    contrasts: list[dict[str, Any]] = []
    decisions: dict[str, str] = {}
    for order_index, order in enumerate(ORDERS):
        for alpha_index, alpha in enumerate(alphas):
            selected = filter_scope(rows, alpha=alpha, order=order)
            scope_effects, scope_contrasts, status = infer_scope(
                selected,
                scope="order_dose",
                group="overall",
                order=order,
                alpha=alpha,
                iterations=args.bootstrap_iterations,
                seed=args.seed + order_index * 10_000 + alpha_index * 100,
            )
            effects.extend(scope_effects)
            contrasts.extend(scope_contrasts)
            decisions[f"{order}:alpha={alpha:g}"] = status

    max_alpha = max(alphas)
    for type_index, stress_type in enumerate(stress_types):
        selected = filter_scope(
            rows, alpha=max_alpha, order="overall", stress_type=stress_type
        )
        type_effects, type_contrasts, status = infer_scope(
            selected,
            scope="stress_type",
            group=stress_type,
            order="overall",
            alpha=max_alpha,
            iterations=args.bootstrap_iterations,
            seed=args.seed + 100_000 + type_index * 1000,
        )
        effects.extend(type_effects)
        contrasts.extend(type_contrasts)
        decisions[f"stress_type={stress_type}:alpha={max_alpha:g}"] = status

    calibration = calibration_rows(
        rows,
        alpha=max_alpha,
        iterations=args.bootstrap_iterations,
        seed=args.seed + 300_000,
    )
    energy_matched_contrasts: list[dict[str, Any]] = []
    energy_matched_decisions: dict[str, str] = {}
    has_energy_matched = any(
        str(row.get("direction_type")) in ENERGY_MATCHED_CONTROLS
        for row in rows
    )
    if has_energy_matched:
        for order_index, order in enumerate(ORDERS):
            for alpha_index, alpha in enumerate(alphas):
                selected = filter_scope(rows, alpha=alpha, order=order)
                scope_rows, status = infer_energy_matched_scope(
                    selected,
                    order=order,
                    alpha=alpha,
                    iterations=args.bootstrap_iterations,
                    seed=(
                        args.seed
                        + 500_000
                        + order_index * 10_000
                        + alpha_index * 100
                    ),
                )
                energy_matched_contrasts.extend(scope_rows)
                energy_matched_decisions[f"{order}:alpha={alpha:g}"] = status
    energy = intervention_energy_rows(
        rows,
        iterations=args.bootstrap_iterations,
        seed=args.seed + 600_000,
    )
    noop = [row for row in rows if float(row.get("alpha", -1)) == 0.0]
    audit = {
        "input": str(args.input.resolve()),
        "input_rows": len(rows),
        "source_items": len({str(row["subset_id"]) for row in rows}),
        "image_clusters": len({str(row.get("image_id", "")) for row in rows}),
        "alphas": alphas,
        "stress_types": stress_types,
        "designs": sorted(designs),
        "projection_centers": sorted(projection_centers),
        "noop_margin_change_abs_max": max(
            (abs(float(row.get("delta_expected_margin") or 0.0)) for row in noop),
            default=0.0,
        ),
        "noop_choice_flip_rate": (
            float(np.mean([bool(row.get("changed_choice")) for row in noop]))
            if noop
            else 0.0
        ),
        "bootstrap_iterations": args.bootstrap_iterations,
        "seed": args.seed,
        "decisions": decisions,
        "has_energy_matched_controls": has_energy_matched,
        "energy_matched_decisions": energy_matched_decisions,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "paired_residual_effects.csv", effects)
    write_csv(args.output_dir / "paired_residual_contrasts.csv", contrasts)
    write_csv(args.output_dir / "paired_residual_calibration.csv", calibration)
    write_csv(
        args.output_dir / "energy_matched_contrasts.csv",
        energy_matched_contrasts,
    )
    write_csv(
        args.output_dir / "intervention_energy_summary.csv",
        energy,
    )
    (args.output_dir / "paired_residual_audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True), encoding="utf-8"
    )

    headline_effects = [
        row
        for row in effects
        if row["scope"] == "order_dose"
        and row["alpha"] == max_alpha
        and row["direction_type"] == "stress_pc1"
    ]
    headline_contrasts = [
        row
        for row in contrasts
        if row["scope"] == "order_dose"
        and row["alpha"] == max_alpha
    ]
    headline_energy_matched = [
        row
        for row in energy_matched_contrasts
        if row["alpha"] == max_alpha
    ]
    report = [
        "# Paired-Residual E5 Full Audit",
        "",
        f"- input rows: `{len(rows)}`",
        f"- source items: `{audit['source_items']}`",
        f"- image clusters: `{audit['image_clusters']}`",
        f"- alpha values: `{alphas}`",
        f"- no-op margin max: `{audit['noop_margin_change_abs_max']}`",
        f"- no-op flip rate: `{audit['noop_choice_flip_rate']}`",
        "",
        "## Stress-direction damage at maximum alpha",
        "",
        *markdown_table(
            ["order", "n", "damage", "item CI", "image-cluster CI"],
            [
                (
                    row["evaluation_order"],
                    row["n_source_items"],
                    row["mean_margin_damage"],
                    f"[{row['item_ci_low_95']:.5f}, {row['item_ci_high_95']:.5f}]",
                    (
                        f"[{row['image_cluster_ci_low_95']:.5f}, "
                        f"{row['image_cluster_ci_high_95']:.5f}]"
                    ),
                )
                for row in headline_effects
            ],
        ),
        "",
        "## Stress-specific contrasts at maximum alpha",
        "",
        *markdown_table(
            ["order", "control", "excess", "cluster CI", "paired dz"],
            [
                (
                    row["evaluation_order"],
                    row["control_direction"],
                    row["stress_minus_control_damage"],
                    (
                        f"[{row['image_cluster_ci_low_95']:.5f}, "
                        f"{row['image_cluster_ci_high_95']:.5f}]"
                    ),
                    row["paired_cohens_dz"],
                )
                for row in headline_contrasts
            ],
        ),
        "",
        "## Stress-energy-matched control contrasts",
        "",
        *(
            markdown_table(
                [
                    "order",
                    "control",
                    "excess",
                    "cluster CI",
                    "max |energy mismatch|",
                ],
                [
                    (
                        row["evaluation_order"],
                        row["control_direction"],
                        row["stress_minus_control_damage"],
                        (
                            f"[{row['image_cluster_ci_low_95']:.5f}, "
                            f"{row['image_cluster_ci_high_95']:.5f}]"
                        ),
                        row[
                            "max_abs_stress_minus_control_removed_norm"
                        ],
                    )
                    for row in headline_energy_matched
                ],
            )
            if headline_energy_matched
            else ["No energy-matched controls were present in the input."]
        ),
        "",
        "## Baseline-relative calibration",
        "",
        *markdown_table(
            ["order", "baseline", "damage", "ratio of means", "flip rate"],
            [
                (
                    row["evaluation_order"],
                    row["mean_baseline_expected_margin"],
                    row["mean_stress_margin_damage"],
                    row["ratio_of_mean_damage_to_mean_baseline"],
                    row["choice_flip_rate"],
                )
                for row in calibration
            ],
        ),
        "",
    ]
    (args.output_dir / "paired_residual_full_report.md").write_text(
        "\n".join(report), encoding="utf-8"
    )
    print("Paired-residual E5 full audit complete.")
    print(f"- input rows: {len(rows)}")
    print(f"- source items: {audit['source_items']}")
    print(f"- image clusters: {audit['image_clusters']}")
    print(f"- output directory: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
