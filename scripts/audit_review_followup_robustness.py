#!/usr/bin/env python3
"""Reviewer-follow-up audits for clustered dependence, margin, and PC1 identity.

This script is analysis-only. It consumes an item-level preserve-anchor export,
the E4 metadata/vector cache, and optionally the held-out E5 raw output. It
never loads a model and never modifies experiment outputs.

The three audits intentionally share the same strict-correct item cohort:

1. image-cluster bootstrap for structural and held-out intervention estimates;
2. structural-effect sensitivity to the baseline expected A/B logit margin;
3. overlap of pooled PC1 directions with option-order and condition-mean axes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
from scipy.stats import rankdata
from sklearn.decomposition import PCA


ORDERS = ("original", "swapped")
FAMILIES = {
    "stress": ("structured_stress_original", "structured_stress_swapped"),
    "preserve": ("preserve_original", "preserve_swapped"),
    "lexical": ("lexical_original", "lexical_swapped"),
}
CONDITION_LOOKUP = {
    condition: (family, order)
    for family, conditions in FAMILIES.items()
    for order, condition in zip(ORDERS, conditions)
}
E5_CONTROLS = ("random", "preserve_pc1", "lexical_pc1")


def finite_float(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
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
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")


def split_value(subset_id: str, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{subset_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(2**64)


def paired_dz(values: np.ndarray, weights: np.ndarray | None = None) -> float:
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return float("nan")
    if weights is None:
        if len(values) < 2:
            return float("nan")
        sd = float(np.std(values, ddof=1))
        mean = float(np.mean(values))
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


def item_bootstrap(
    values: np.ndarray,
    statistic: Callable[[np.ndarray, np.ndarray | None], float],
    *,
    iterations: int,
    seed: int,
) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    estimates = np.empty(iterations, dtype=np.float64)
    for index in range(iterations):
        draw = rng.integers(0, len(values), size=len(values))
        estimates[index] = statistic(values[draw], None)
    return (
        statistic(values, None),
        float(np.quantile(estimates, 0.025)),
        float(np.quantile(estimates, 0.975)),
    )


def cluster_bootstrap(
    values: np.ndarray,
    clusters: np.ndarray,
    statistic: Callable[[np.ndarray, np.ndarray | None], float],
    *,
    iterations: int,
    seed: int,
) -> tuple[float, float, float]:
    """Pairs cluster bootstrap while retaining item-weighted point estimates."""

    values = np.asarray(values, dtype=np.float64)
    clusters = np.asarray(clusters, dtype=object)
    if len(values) != len(clusters):
        raise ValueError("values and clusters must have the same length")
    unique, inverse = np.unique(clusters, return_inverse=True)
    if not len(unique):
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    estimates = np.empty(iterations, dtype=np.float64)
    for index in range(iterations):
        sampled = rng.integers(0, len(unique), size=len(unique))
        cluster_counts = np.bincount(sampled, minlength=len(unique))
        item_weights = cluster_counts[inverse].astype(np.float64)
        estimates[index] = statistic(values, item_weights)
    return (
        statistic(values, None),
        float(np.quantile(estimates, 0.025)),
        float(np.quantile(estimates, 0.975)),
    )


def weighted_mean(values: np.ndarray, weights: np.ndarray | None) -> float:
    if weights is None:
        return float(np.mean(values))
    denominator = float(np.sum(weights))
    return float(np.sum(weights * values) / denominator)


def weighted_fraction_positive(
    values: np.ndarray, weights: np.ndarray | None
) -> float:
    return weighted_mean((values > 0).astype(np.float64), weights)


def bootstrap_row(
    *,
    analysis: str,
    metric: str,
    values: np.ndarray,
    clusters: np.ndarray,
    statistic: Callable[[np.ndarray, np.ndarray | None], float],
    iterations: int,
    seed: int,
) -> dict[str, Any]:
    point, item_low, item_high = item_bootstrap(
        values, statistic, iterations=iterations, seed=seed
    )
    _, cluster_low, cluster_high = cluster_bootstrap(
        values, clusters, statistic, iterations=iterations, seed=seed + 100_000
    )
    return {
        "analysis": analysis,
        "metric": metric,
        "n_items": int(len(values)),
        "n_image_clusters": int(len(set(clusters.tolist()))),
        "estimate": point,
        "item_bootstrap_ci_low_95": item_low,
        "item_bootstrap_ci_high_95": item_high,
        "image_cluster_ci_low_95": cluster_low,
        "image_cluster_ci_high_95": cluster_high,
        "cluster_to_item_ci_width_ratio": (
            (cluster_high - cluster_low) / (item_high - item_low)
            if item_high > item_low
            else None
        ),
    }


def structural_items(
    structural_path: Path,
) -> tuple[list[dict[str, Any]], set[str]]:
    required = {
        "subset_id",
        "stress_type",
        "preserve_anchor_delta_original",
        "preserve_anchor_delta_swapped",
        "preserve_anchor_delta_paired_mean",
    }
    rows = load_csv(structural_path)
    if not rows:
        raise ValueError(f"No rows in {structural_path}")
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"{structural_path} missing fields: {sorted(missing)}")
    output: list[dict[str, Any]] = []
    for row in rows:
        original = finite_float(row["preserve_anchor_delta_original"])
        swapped = finite_float(row["preserve_anchor_delta_swapped"])
        balanced = finite_float(row["preserve_anchor_delta_paired_mean"])
        if original is None or swapped is None or balanced is None:
            continue
        output.append(
            {
                "subset_id": str(row["subset_id"]),
                "stress_type": str(row["stress_type"]),
                "delta_original": original,
                "delta_swapped": swapped,
                "delta_balanced": balanced,
            }
        )
    return output, {row["subset_id"] for row in output}


def scan_e4_metadata(
    path: Path,
    *,
    target_layer: int,
    subset_ids: set[str],
) -> tuple[
    dict[str, str],
    dict[str, dict[str, float]],
    list[dict[str, Any]],
    dict[str, int],
]:
    """Scan the large E4 metadata once and retain only target-layer rows."""

    image_by_id: dict[str, str] = {}
    stress_margins: dict[str, dict[str, float]] = defaultdict(dict)
    selected: list[dict[str, Any]] = []
    condition_counts: Counter[str] = Counter()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            subset_id = str(row.get("subset_id"))
            if subset_id not in subset_ids:
                continue
            image_id = str(row.get("image_id", ""))
            if image_id:
                previous = image_by_id.setdefault(subset_id, image_id)
                if previous != image_id:
                    raise ValueError(f"Multiple image IDs for {subset_id}")
            if int(row.get("layer_id", -1)) != int(target_layer):
                continue
            condition = str(row.get("condition_name"))
            if condition not in CONDITION_LOOKUP:
                continue
            family, order = CONDITION_LOOKUP[condition]
            condition_counts[condition] += 1
            selected.append(
                {
                    "subset_id": subset_id,
                    "image_id": image_id,
                    "stress_type": str(row.get("stress_type", "")),
                    "family": family,
                    "order": order,
                    "condition_name": condition,
                    "vector_index": int(row["vector_index"]),
                }
            )
            if family == "stress":
                margin = finite_float(row.get("A_minus_B_margin"))
                if margin is not None:
                    expected_margin = margin if order == "original" else -margin
                    if order in stress_margins[subset_id]:
                        raise ValueError(
                            f"Duplicate stress margin for {subset_id}/{order}"
                        )
                    stress_margins[subset_id][order] = expected_margin
    missing_images = subset_ids - set(image_by_id)
    if missing_images:
        raise ValueError(
            f"{len(missing_images)} structural items lack E4 image IDs; "
            f"examples={sorted(missing_images)[:5]}"
        )
    return (
        image_by_id,
        dict(stress_margins),
        selected,
        dict(condition_counts),
    )


def run_cluster_audit(
    structural: list[dict[str, Any]],
    image_by_id: dict[str, str],
    *,
    intervention_path: Path | None,
    alpha: float,
    iterations: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    clusters = np.asarray(
        [image_by_id[row["subset_id"]] for row in structural], dtype=object
    )
    for offset, field in enumerate(
        ("delta_original", "delta_swapped", "delta_balanced")
    ):
        values = np.asarray([row[field] for row in structural], dtype=np.float64)
        rows.append(
            bootstrap_row(
                analysis="structural",
                metric=f"mean_{field}",
                values=values,
                clusters=clusters,
                statistic=weighted_mean,
                iterations=iterations,
                seed=seed + offset,
            )
        )
    balanced = np.asarray(
        [row["delta_balanced"] for row in structural], dtype=np.float64
    )
    rows.append(
        bootstrap_row(
            analysis="structural",
            metric="paired_cohens_dz_balanced",
            values=balanced,
            clusters=clusters,
            statistic=paired_dz,
            iterations=iterations,
            seed=seed + 10,
        )
    )
    rows.append(
        bootstrap_row(
            analysis="structural",
            metric="fraction_items_balanced_delta_gt_zero",
            values=balanced,
            clusters=clusters,
            statistic=weighted_fraction_positive,
            iterations=iterations,
            seed=seed + 11,
        )
    )

    intervention_audit: dict[str, Any] | None = None
    if intervention_path is not None:
        raw = load_jsonl(intervention_path)
        grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
        intervention_images: dict[str, str] = {}
        for row in raw:
            if float(row.get("alpha", -1)) != float(alpha):
                continue
            direction = str(row.get("direction_type"))
            if direction not in {"stress_pc1", *E5_CONTROLS}:
                continue
            value = finite_float(row.get("delta_expected_margin"))
            if value is None:
                continue
            subset_id = str(row["subset_id"])
            grouped[(direction, subset_id)].append(value)
            image_id = str(row.get("image_id", ""))
            if image_id:
                previous = intervention_images.setdefault(subset_id, image_id)
                if previous != image_id:
                    raise ValueError(f"Multiple E5 image IDs for {subset_id}")
        item_maps: dict[str, dict[str, float]] = defaultdict(dict)
        for (direction, subset_id), values in grouped.items():
            item_maps[direction][subset_id] = float(np.mean(values))

        stress = item_maps["stress_pc1"]
        stress_ids = sorted(stress)
        stress_damage = np.asarray([-stress[item] for item in stress_ids])
        stress_clusters = np.asarray(
            [intervention_images[item] for item in stress_ids], dtype=object
        )
        rows.append(
            bootstrap_row(
                analysis="intervention",
                metric=f"stress_pc1_margin_damage_alpha_{alpha:g}",
                values=stress_damage,
                clusters=stress_clusters,
                statistic=weighted_mean,
                iterations=iterations,
                seed=seed + 100,
            )
        )
        for offset, control in enumerate(E5_CONTROLS, start=110):
            common = sorted(set(stress) & set(item_maps[control]))
            excess = np.asarray(
                [
                    (-stress[item]) - (-item_maps[control][item])
                    for item in common
                ],
                dtype=np.float64,
            )
            contrast_clusters = np.asarray(
                [intervention_images[item] for item in common], dtype=object
            )
            rows.append(
                bootstrap_row(
                    analysis="intervention",
                    metric=f"stress_minus_{control}_damage_alpha_{alpha:g}",
                    values=excess,
                    clusters=contrast_clusters,
                    statistic=weighted_mean,
                    iterations=iterations,
                    seed=seed + offset,
                )
            )
        intervention_audit = {
            "path": str(intervention_path.resolve()),
            "alpha": alpha,
            "raw_rows": len(raw),
            "stress_items": len(stress_ids),
            "stress_image_clusters": len(set(stress_clusters.tolist())),
        }

    cluster_sizes = Counter(clusters.tolist())
    audit = {
        "structural_items": len(structural),
        "structural_image_clusters": len(cluster_sizes),
        "mean_items_per_image": float(np.mean(list(cluster_sizes.values()))),
        "median_items_per_image": float(np.median(list(cluster_sizes.values()))),
        "max_items_per_image": int(max(cluster_sizes.values())),
        "bootstrap_iterations": iterations,
        "seed": seed,
        "intervention": intervention_audit,
    }
    return rows, audit


def correlation(values_x: np.ndarray, values_y: np.ndarray) -> float:
    if len(values_x) < 2:
        return float("nan")
    return float(np.corrcoef(values_x, values_y)[0, 1])


def clustered_correlation_ci(
    x: np.ndarray,
    y: np.ndarray,
    clusters: np.ndarray,
    *,
    rank: bool,
    iterations: int,
    seed: int,
) -> tuple[float, float, float]:
    if rank:
        point = correlation(rankdata(x), rankdata(y))
    else:
        point = correlation(x, y)
    unique, inverse = np.unique(clusters, return_inverse=True)
    rng = np.random.default_rng(seed)
    estimates = np.empty(iterations, dtype=np.float64)
    for iteration in range(iterations):
        draw = rng.integers(0, len(unique), size=len(unique))
        counts = np.bincount(draw, minlength=len(unique))
        indices = np.repeat(np.arange(len(x)), counts[inverse])
        bx, by = x[indices], y[indices]
        estimates[iteration] = (
            correlation(rankdata(bx), rankdata(by))
            if rank
            else correlation(bx, by)
        )
    return (
        point,
        float(np.nanquantile(estimates, 0.025)),
        float(np.nanquantile(estimates, 0.975)),
    )


def cluster_robust_ols(
    y: np.ndarray, x: np.ndarray, clusters: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """OLS coefficients and CR1 cluster-robust standard errors."""

    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    residual = y - x @ beta
    bread = np.linalg.pinv(x.T @ x)
    meat = np.zeros((x.shape[1], x.shape[1]), dtype=np.float64)
    unique = np.unique(clusters)
    for cluster in unique:
        mask = clusters == cluster
        score = x[mask].T @ residual[mask]
        meat += np.outer(score, score)
    n, k, g = len(y), x.shape[1], len(unique)
    correction = (g / (g - 1)) * ((n - 1) / (n - k)) if g > 1 and n > k else 1.0
    covariance = correction * bread @ meat @ bread
    return beta, np.sqrt(np.maximum(np.diag(covariance), 0.0))


def run_margin_audit(
    structural: list[dict[str, Any]],
    image_by_id: dict[str, str],
    stress_margins: dict[str, dict[str, float]],
    *,
    iterations: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    complete: list[dict[str, Any]] = []
    for row in structural:
        margins = stress_margins.get(row["subset_id"], {})
        if all(order in margins for order in ORDERS):
            complete.append(
                {
                    **row,
                    "image_id": image_by_id[row["subset_id"]],
                    "margin_original": margins["original"],
                    "margin_swapped": margins["swapped"],
                    "margin_balanced": 0.5
                    * (margins["original"] + margins["swapped"]),
                    "margin_min": min(margins["original"], margins["swapped"]),
                }
            )
    if not complete:
        raise ValueError("No structural items have complete E4 stress margins")

    correlations: list[dict[str, Any]] = []
    scopes = (
        ("original", "delta_original", "margin_original"),
        ("swapped", "delta_swapped", "margin_swapped"),
        ("order_balanced", "delta_balanced", "margin_balanced"),
        ("minimum_order_margin", "delta_balanced", "margin_min"),
    )
    for scope_index, (scope, delta_field, margin_field) in enumerate(scopes):
        delta = np.asarray([row[delta_field] for row in complete])
        margin = np.asarray([row[margin_field] for row in complete])
        clusters = np.asarray([row["image_id"] for row in complete], dtype=object)
        for method_index, method in enumerate(("pearson", "spearman")):
            estimate, low, high = clustered_correlation_ci(
                delta,
                margin,
                clusters,
                rank=method == "spearman",
                iterations=iterations,
                seed=seed + scope_index * 10 + method_index,
            )
            correlations.append(
                {
                    "scope": scope,
                    "method": method,
                    "n_items": len(complete),
                    "n_image_clusters": len(set(clusters.tolist())),
                    "correlation": estimate,
                    "image_cluster_ci_low_95": low,
                    "image_cluster_ci_high_95": high,
                }
            )

    margins = np.asarray([row["margin_balanced"] for row in complete])
    deltas = np.asarray([row["delta_balanced"] for row in complete])
    clusters = np.asarray([row["image_id"] for row in complete], dtype=object)
    boundaries = np.quantile(margins, [0.25, 0.5, 0.75])
    quartile_index = np.digitize(margins, boundaries, right=True)
    quartiles: list[dict[str, Any]] = []
    for quartile in range(4):
        mask = quartile_index == quartile
        point, low, high = cluster_bootstrap(
            deltas[mask],
            clusters[mask],
            weighted_mean,
            iterations=iterations,
            seed=seed + 100 + quartile,
        )
        quartiles.append(
            {
                "margin_quartile": quartile + 1,
                "n_items": int(np.sum(mask)),
                "n_image_clusters": len(set(clusters[mask].tolist())),
                "margin_min": float(np.min(margins[mask])),
                "margin_max": float(np.max(margins[mask])),
                "mean_margin": float(np.mean(margins[mask])),
                "mean_balanced_delta": point,
                "image_cluster_ci_low_95": low,
                "image_cluster_ci_high_95": high,
                "fraction_delta_gt_zero": float(np.mean(deltas[mask] > 0)),
            }
        )

    stress_types = sorted({row["stress_type"] for row in complete})
    margin_z = (margins - np.mean(margins)) / np.std(margins, ddof=1)
    columns = ["intercept", "margin_z"]
    x_parts = [np.ones(len(complete)), margin_z]
    for stress_type in stress_types[1:]:
        columns.append(f"stress_type_{stress_type}")
        x_parts.append(
            np.asarray(
                [float(row["stress_type"] == stress_type) for row in complete]
            )
        )
    x = np.column_stack(x_parts)
    beta, standard_error = cluster_robust_ols(deltas, x, clusters)
    regression = [
        {
            "term": term,
            "coefficient": float(coefficient),
            "cluster_robust_se": float(se),
            "ci_low_95": float(coefficient - 1.96 * se),
            "ci_high_95": float(coefficient + 1.96 * se),
        }
        for term, coefficient, se in zip(columns, beta, standard_error)
    ]
    audit = {
        "complete_items": len(complete),
        "image_clusters": len(set(clusters.tolist())),
        "stress_types": stress_types,
        "reference_stress_type": stress_types[0],
        "margin_definition": (
            "mean of expected A/B logit margins for structured-stress original "
            "and swapped prompts at the audited target layer"
        ),
        "quartile_boundaries": boundaries.tolist(),
        "bootstrap_iterations": iterations,
        "seed": seed,
    }
    return correlations, quartiles, regression, audit


def normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(vector))
    if norm == 0:
        raise ValueError("Cannot normalize a zero vector")
    return vector / norm


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.clip(np.dot(normalize(left), normalize(right)), -1.0, 1.0))


def run_overlap_audit(
    vector_path: Path,
    selected_metadata: list[dict[str, Any]],
    structural_ids: set[str],
    *,
    target_layer: int,
    discovery_fraction: float,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    discovery_ids = {
        subset_id
        for subset_id in structural_ids
        if split_value(subset_id, seed) < discovery_fraction
    }
    grouped: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for row in selected_metadata:
        subset_id = row["subset_id"]
        if subset_id not in discovery_ids:
            continue
        family, order = row["family"], row["order"]
        if order in grouped[subset_id][family]:
            raise ValueError(f"Duplicate E4 vector for {subset_id}/{family}/{order}")
        grouped[subset_id][family][order] = int(row["vector_index"])
    complete_ids = sorted(
        subset_id
        for subset_id in discovery_ids
        if subset_id in grouped
        and all(
            all(order in grouped[subset_id][family] for order in ORDERS)
            for family in FAMILIES
        )
    )
    if not complete_ids:
        raise ValueError("No complete discovery items for the direction-overlap audit")

    vectors = np.load(vector_path, mmap_mode="r")
    matrices: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
    for family in FAMILIES:
        for order in ORDERS:
            indices = [grouped[item][family][order] for item in complete_ids]
            matrices[family][order] = np.asarray(vectors[indices], dtype=np.float32)

    pc1: dict[str, np.ndarray] = {}
    means: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
    order_axes: dict[str, np.ndarray] = {}
    balanced_means: dict[str, np.ndarray] = {}
    explained_variance: dict[str, float] = {}
    pc1_to_pc2_variance_ratio: dict[str, float] = {}
    randomized_solver_stability: dict[str, float] = {}
    for family in FAMILIES:
        pooled = np.vstack([matrices[family][order] for order in ORDERS])
        model = PCA(
            n_components=2,
            svd_solver="randomized",
            random_state=seed,
            iterated_power=7,
        )
        model.fit(pooled)
        pc1[family] = normalize(model.components_[0])
        explained_variance[family] = float(model.explained_variance_ratio_[0])
        pc1_to_pc2_variance_ratio[family] = float(
            model.explained_variance_[0] / model.explained_variance_[1]
        )
        repeat = PCA(
            n_components=2,
            svd_solver="randomized",
            random_state=seed + 1,
            iterated_power=7,
        )
        repeat.fit(pooled)
        randomized_solver_stability[family] = abs(
            cosine(pc1[family], repeat.components_[0])
        )
        for order in ORDERS:
            means[family][order] = matrices[family][order].mean(axis=0)
        order_axes[family] = normalize(
            means[family]["original"] - means[family]["swapped"]
        )
        balanced_means[family] = 0.5 * (
            means[family]["original"] + means[family]["swapped"]
        )

    global_order_axis = normalize(
        np.mean(
            np.vstack(
                [
                    means[family]["original"] - means[family]["swapped"]
                    for family in FAMILIES
                ]
            ),
            axis=0,
        )
    )
    semantic_axes = {
        "stress_minus_preserve_mean": normalize(
            balanced_means["stress"] - balanced_means["preserve"]
        ),
        "stress_minus_lexical_mean": normalize(
            balanced_means["stress"] - balanced_means["lexical"]
        ),
        "preserve_minus_lexical_mean": normalize(
            balanced_means["preserve"] - balanced_means["lexical"]
        ),
    }
    comparison_axes = {
        **{f"{family}_order_axis": axis for family, axis in order_axes.items()},
        "global_order_axis": global_order_axis,
        **semantic_axes,
        "preserve_pooled_pc1": pc1["preserve"],
        "lexical_pooled_pc1": pc1["lexical"],
    }
    output = []
    for target_family in FAMILIES:
        for name, axis in comparison_axes.items():
            value = cosine(pc1[target_family], axis)
            output.append(
                {
                    "target_direction": f"{target_family}_pooled_pc1",
                    "comparison_direction": name,
                    "signed_cosine": value,
                    "absolute_cosine": abs(value),
                    "angle_degrees_sign_invariant": float(
                        np.degrees(np.arccos(np.clip(abs(value), 0.0, 1.0)))
                    ),
                }
            )
    audit = {
        "vector_path": str(vector_path.resolve()),
        "target_layer": target_layer,
        "strict_correct_items": len(structural_ids),
        "discovery_items_requested": len(discovery_ids),
        "complete_discovery_items": len(complete_ids),
        "discovery_fraction": discovery_fraction,
        "split_seed": seed,
        "vector_dim": int(vectors.shape[1]),
        "pooled_pc1_explained_variance_ratio": explained_variance,
        "pc1_to_pc2_variance_ratio": pc1_to_pc2_variance_ratio,
        "randomized_solver_split_seed_pc1_overlap": randomized_solver_stability,
        "definitions": {
            "pooled_pc1": (
                "PC1 of centered original- and swapped-order states pooled as "
                "separate discovery rows"
            ),
            "family_order_axis": (
                "discovery mean(original state) minus mean(swapped state)"
            ),
            "global_order_axis": (
                "mean of stress, preserve, and lexical family order differences"
            ),
            "semantic_mean_axis": (
                "difference between order-balanced discovery family means"
            ),
            "absolute_cosine": "sign-invariant because PCA signs are arbitrary",
            "solver_stability": (
                "absolute PC1 cosine from randomized SVD fits using seed and seed+1"
            ),
        },
    }
    return output, audit


def markdown_table(
    headers: list[str], rows: Iterable[Iterable[object]]
) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        formatted = []
        for value in row:
            if isinstance(value, float):
                formatted.append(f"{value:.6f}")
            else:
                formatted.append(str(value))
        lines.append("| " + " | ".join(formatted) + " |")
    return lines


def write_reports(
    output_dir: Path,
    *,
    cluster_rows: list[dict[str, Any]],
    cluster_audit: dict[str, Any],
    correlations: list[dict[str, Any]],
    quartiles: list[dict[str, Any]],
    regression: list[dict[str, Any]],
    margin_audit: dict[str, Any],
    overlaps: list[dict[str, Any]],
    overlap_audit: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "cluster_dependency_summary.csv", cluster_rows)
    write_json(output_dir / "cluster_dependency_audit.json", cluster_audit)
    cluster_report = [
        "# Image-Cluster Dependence Audit",
        "",
        (
            f"- structural items: `{cluster_audit['structural_items']}`; "
            f"unique images: `{cluster_audit['structural_image_clusters']}`"
        ),
        (
            "- inference: ordinary source-item bootstrap is shown beside a "
            "pairs bootstrap over image IDs"
        ),
        "",
        *markdown_table(
            [
                "analysis",
                "metric",
                "n",
                "images",
                "estimate",
                "item CI",
                "image-cluster CI",
                "width ratio",
            ],
            [
                (
                    row["analysis"],
                    row["metric"],
                    row["n_items"],
                    row["n_image_clusters"],
                    row["estimate"],
                    (
                        f"[{row['item_bootstrap_ci_low_95']:.6f}, "
                        f"{row['item_bootstrap_ci_high_95']:.6f}]"
                    ),
                    (
                        f"[{row['image_cluster_ci_low_95']:.6f}, "
                        f"{row['image_cluster_ci_high_95']:.6f}]"
                    ),
                    (
                        ""
                        if row["cluster_to_item_ci_width_ratio"] is None
                        else row["cluster_to_item_ci_width_ratio"]
                    ),
                )
                for row in cluster_rows
            ],
        ),
        "",
    ]
    (output_dir / "cluster_dependency_report.md").write_text(
        "\n".join(cluster_report), encoding="utf-8"
    )

    write_csv(output_dir / "margin_correlations.csv", correlations)
    write_csv(output_dir / "margin_quartile_summary.csv", quartiles)
    write_csv(output_dir / "margin_cluster_robust_regression.csv", regression)
    write_json(output_dir / "margin_sensitivity_audit.json", margin_audit)
    margin_report = [
        "# Baseline-Margin Sensitivity Audit",
        "",
        (
            f"- complete strict-correct items: `{margin_audit['complete_items']}`; "
            f"unique images: `{margin_audit['image_clusters']}`"
        ),
        "- confidence proxy: expected A/B logit margin under structured stress",
        "",
        "## Correlation",
        "",
        *markdown_table(
            ["scope", "method", "correlation", "image-cluster 95% CI"],
            [
                (
                    row["scope"],
                    row["method"],
                    row["correlation"],
                    (
                        f"[{row['image_cluster_ci_low_95']:.6f}, "
                        f"{row['image_cluster_ci_high_95']:.6f}]"
                    ),
                )
                for row in correlations
            ],
        ),
        "",
        "## Order-balanced margin quartiles",
        "",
        *markdown_table(
            ["quartile", "n", "mean margin", "mean delta", "cluster 95% CI", "% > 0"],
            [
                (
                    row["margin_quartile"],
                    row["n_items"],
                    row["mean_margin"],
                    row["mean_balanced_delta"],
                    (
                        f"[{row['image_cluster_ci_low_95']:.6f}, "
                        f"{row['image_cluster_ci_high_95']:.6f}]"
                    ),
                    row["fraction_delta_gt_zero"],
                )
                for row in quartiles
            ],
        ),
        "",
        "## Cluster-robust regression",
        "",
        *markdown_table(
            ["term", "coefficient", "cluster SE", "95% CI"],
            [
                (
                    row["term"],
                    row["coefficient"],
                    row["cluster_robust_se"],
                    f"[{row['ci_low_95']:.6f}, {row['ci_high_95']:.6f}]",
                )
                for row in regression
            ],
        ),
        "",
    ]
    (output_dir / "margin_sensitivity_report.md").write_text(
        "\n".join(margin_report), encoding="utf-8"
    )

    write_csv(output_dir / "direction_overlap_summary.csv", overlaps)
    write_json(output_dir / "direction_overlap_audit.json", overlap_audit)
    overlap_report = [
        "# Pooled-PC1 Direction-Identity Audit",
        "",
        (
            f"- target layer: `{overlap_audit['target_layer']}`; "
            f"complete discovery items: `{overlap_audit['complete_discovery_items']}`"
        ),
        (
            "- all values are absolute cosine similarities; PCA sign is "
            "arbitrary, so the reported angle is sign-invariant"
        ),
        "",
        *markdown_table(
            ["target", "comparison", "|cosine|", "angle"],
            [
                (
                    row["target_direction"],
                    row["comparison_direction"],
                    row["absolute_cosine"],
                    row["angle_degrees_sign_invariant"],
                )
                for row in overlaps
            ],
        ),
        "",
    ]
    (output_dir / "direction_overlap_report.md").write_text(
        "\n".join(overlap_report), encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structural-csv", type=Path, required=True)
    parser.add_argument("--e4-metadata", type=Path, required=True)
    parser.add_argument("--e4-vectors", type=Path, required=True)
    parser.add_argument("--intervention-jsonl", type=Path)
    parser.add_argument("--target-layer", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--intervention-alpha", type=float, default=1.0)
    parser.add_argument("--discovery-fraction", type=float, default=0.8)
    parser.add_argument("--bootstrap-iterations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    structural, structural_ids = structural_items(args.structural_csv)
    image_by_id, margins, selected_metadata, condition_counts = scan_e4_metadata(
        args.e4_metadata,
        target_layer=args.target_layer,
        subset_ids=structural_ids,
    )
    cluster_rows, cluster_audit = run_cluster_audit(
        structural,
        image_by_id,
        intervention_path=args.intervention_jsonl,
        alpha=args.intervention_alpha,
        iterations=args.bootstrap_iterations,
        seed=args.seed,
    )
    correlations, quartiles, regression, margin_audit = run_margin_audit(
        structural,
        image_by_id,
        margins,
        iterations=args.bootstrap_iterations,
        seed=args.seed + 10_000,
    )
    overlaps, overlap_audit = run_overlap_audit(
        args.e4_vectors,
        selected_metadata,
        structural_ids,
        target_layer=args.target_layer,
        discovery_fraction=args.discovery_fraction,
        seed=args.seed,
    )
    cluster_audit.update(
        {
            "structural_path": str(args.structural_csv.resolve()),
            "e4_metadata_path": str(args.e4_metadata.resolve()),
            "target_layer": args.target_layer,
            "target_layer_condition_counts": condition_counts,
        }
    )
    margin_audit.update(
        {
            "structural_path": str(args.structural_csv.resolve()),
            "e4_metadata_path": str(args.e4_metadata.resolve()),
            "target_layer": args.target_layer,
        }
    )
    write_reports(
        args.output_dir,
        cluster_rows=cluster_rows,
        cluster_audit=cluster_audit,
        correlations=correlations,
        quartiles=quartiles,
        regression=regression,
        margin_audit=margin_audit,
        overlaps=overlaps,
        overlap_audit=overlap_audit,
    )
    print("Reviewer follow-up robustness audits complete.")
    print(f"- structural items: {len(structural)}")
    print(f"- image clusters: {cluster_audit['structural_image_clusters']}")
    print(f"- target layer: {args.target_layer}")
    print(f"- overlap discovery items: {overlap_audit['complete_discovery_items']}")
    print(f"- output directory: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
