#!/usr/bin/env python3
"""Order-aware discovery matrices for the held-out E5 direction (paper Eq. 4).

The functions in this module operate only on cached E4 vectors.  They do not
load a model or alter the held-out source-item split.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from run_s3e_e3_stress_specificity import GROUP_CONDITIONS


DIRECTION_ESTIMATORS = (
    "pooled_current",
    "order_balanced",
    "order_residualized",
    "matching_order",
    "paired_residual_mean_aware",
)
ORDER_NAMES = ("original", "swapped")


def validate_direction_estimator(value: str) -> str:
    estimator = str(value).strip()
    if estimator not in DIRECTION_ESTIMATORS:
        raise ValueError(
            f"Unknown direction estimator {estimator!r}; "
            f"choose one of {', '.join(DIRECTION_ESTIMATORS)}"
        )
    return estimator


def _condition_vectors(
    vectors: np.ndarray,
    metadata: list[dict[str, Any]],
    subset_ids: set[str],
    condition_group: str,
    layer_id: int,
) -> tuple[list[str], dict[str, dict[str, list[np.ndarray]]], int]:
    conditions = [str(value) for value in GROUP_CONDITIONS[condition_group]]
    condition_set = set(conditions)
    grouped: dict[str, dict[str, list[np.ndarray]]] = defaultdict(
        lambda: defaultdict(list)
    )
    matched_rows = 0
    for row in metadata:
        subset_id = str(row.get("subset_id"))
        condition = str(row.get("condition_name"))
        if (
            subset_id not in subset_ids
            or condition not in condition_set
            or int(row.get("layer_id", -1)) != int(layer_id)
        ):
            continue
        grouped[subset_id][condition].append(
            np.asarray(vectors[int(row["vector_index"])], dtype=np.float32)
        )
        matched_rows += 1
    return conditions, dict(grouped), matched_rows


def direction_estimation_matrix(
    vectors: np.ndarray,
    metadata: list[dict[str, Any]],
    subset_ids: set[str],
    condition_group: str,
    layer_id: int,
    estimator: str,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Build the PCA input matrix for one condition family and layer.

    ``pooled_current`` exactly preserves the confirmatory runner's behavior:
    original- and swapped-order vectors are pooled as separate rows.

    ``order_balanced`` first averages the original/swapped vectors within each
    source item, then fits PCA to one row per complete item.

    ``order_residualized`` uses the same complete-item cohort, subtracts the
    discovery mean separately for each order, and then pools both residualized
    orders.  This removes the global order/answer-position mean while retaining
    within-order, between-item variation.
    """

    estimator = validate_direction_estimator(estimator)
    if estimator in {"matching_order", "paired_residual_mean_aware"}:
        raise ValueError(
            f"{estimator} does not produce one pooled PCA matrix; use its "
            "dedicated estimator"
        )
    conditions, grouped, matched_rows = _condition_vectors(
        vectors, metadata, subset_ids, condition_group, layer_id
    )
    complete_ids = sorted(
        subset_id
        for subset_id, by_condition in grouped.items()
        if all(len(by_condition.get(condition, [])) == 1 for condition in conditions)
    )
    incomplete_ids = sorted(
        subset_id
        for subset_id in subset_ids
        if subset_id not in grouped
        or any(
            len(grouped[subset_id].get(condition, [])) == 0
            for condition in conditions
        )
    )
    duplicate_ids = sorted(
        subset_id
        for subset_id, by_condition in grouped.items()
        if any(len(by_condition.get(condition, [])) > 1 for condition in conditions)
    )

    audit: dict[str, Any] = {
        "direction_estimator": estimator,
        "condition_group": condition_group,
        "conditions": conditions,
        "layer": int(layer_id),
        "requested_source_items": len(subset_ids),
        "source_items_with_any_vector": len(grouped),
        "complete_order_pairs": len(complete_ids),
        "incomplete_order_pairs": len(incomplete_ids),
        "duplicate_item_condition_pairs": len(duplicate_ids),
        "matched_metadata_rows": matched_rows,
    }

    if estimator == "pooled_current":
        condition_set = set(conditions)
        indices = [
            int(row["vector_index"])
            for row in metadata
            if str(row.get("subset_id")) in subset_ids
            and str(row.get("condition_name")) in condition_set
            and int(row.get("layer_id", -1)) == int(layer_id)
        ]
        matrix = (
            np.asarray(vectors[indices], dtype=np.float32) if indices else None
        )
    else:
        if incomplete_ids or duplicate_ids:
            examples = {
                "missing_or_incomplete": incomplete_ids[:5],
                "duplicate": duplicate_ids[:5],
            }
            raise ValueError(
                f"{estimator} requires exactly one vector per discovery item, "
                f"condition, and layer; audit={examples}"
            )
        item_condition_vectors = {
            subset_id: {
                condition: grouped[subset_id][condition][0]
                for condition in conditions
            }
            for subset_id in complete_ids
        }
        if not item_condition_vectors:
            matrix = None
        elif estimator == "order_balanced":
            matrix = np.vstack(
                [
                    np.mean(
                        np.vstack(
                            [
                                item_condition_vectors[subset_id][condition]
                                for condition in conditions
                            ]
                        ),
                        axis=0,
                    )
                    for subset_id in complete_ids
                ]
            ).astype(np.float32)
        else:
            by_condition = {
                condition: np.vstack(
                    [
                        item_condition_vectors[subset_id][condition]
                        for subset_id in complete_ids
                    ]
                ).astype(np.float32)
                for condition in conditions
            }
            residualized = [
                by_condition[condition]
                - by_condition[condition].mean(axis=0, keepdims=True)
                for condition in conditions
            ]
            matrix = np.vstack(residualized).astype(np.float32)
            audit["order_mean_norms_before_residualization"] = {
                condition: float(np.linalg.norm(by_condition[condition].mean(axis=0)))
                for condition in conditions
            }
            audit["order_mean_norms_after_residualization"] = {
                condition: float(np.linalg.norm(value.mean(axis=0)))
                for condition, value in zip(conditions, residualized)
            }

    audit["matrix_rows"] = 0 if matrix is None else int(len(matrix))
    audit["vector_dim"] = (
        None if matrix is None or matrix.ndim != 2 else int(matrix.shape[1])
    )
    return matrix, audit


def matching_order_direction_matrix(
    vectors: np.ndarray,
    metadata: list[dict[str, Any]],
    subset_ids: set[str],
    condition_group: str,
    layer_id: int,
    order: str,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Build a discovery PCA matrix for exactly one option order.

    The returned rows contain one vector per complete discovery source item for
    the requested condition family and order. The caller must apply the
    resulting direction only to evaluation prompts from the same order.
    """

    order = str(order).strip()
    if order not in ORDER_NAMES:
        raise ValueError(f"Unknown option order {order!r}; choose one of {ORDER_NAMES}")
    conditions = [
        condition
        for condition in GROUP_CONDITIONS[condition_group]
        if str(condition).endswith(f"_{order}")
    ]
    if len(conditions) != 1:
        raise ValueError(
            f"Expected one {condition_group!r} condition for order {order!r}; "
            f"found {conditions}"
        )
    condition = conditions[0]
    grouped: dict[str, list[np.ndarray]] = defaultdict(list)
    matched_rows = 0
    for row in metadata:
        subset_id = str(row.get("subset_id"))
        if (
            subset_id not in subset_ids
            or str(row.get("condition_name")) != condition
            or int(row.get("layer_id", -1)) != int(layer_id)
        ):
            continue
        grouped[subset_id].append(
            np.asarray(vectors[int(row["vector_index"])], dtype=np.float32)
        )
        matched_rows += 1

    complete_ids = sorted(
        subset_id for subset_id in subset_ids if len(grouped.get(subset_id, [])) == 1
    )
    incomplete_ids = sorted(
        subset_id for subset_id in subset_ids if len(grouped.get(subset_id, [])) == 0
    )
    duplicate_ids = sorted(
        subset_id for subset_id in subset_ids if len(grouped.get(subset_id, [])) > 1
    )
    if incomplete_ids or duplicate_ids:
        raise ValueError(
            "matching_order requires exactly one discovery vector per source "
            f"item, condition, and layer; missing={incomplete_ids[:5]}, "
            f"duplicate={duplicate_ids[:5]}"
        )
    matrix = (
        np.vstack([grouped[subset_id][0] for subset_id in complete_ids]).astype(np.float32)
        if complete_ids
        else None
    )
    audit = {
        "direction_estimator": "matching_order",
        "matching_order": order,
        "condition_group": condition_group,
        "condition": condition,
        "layer": int(layer_id),
        "requested_source_items": len(subset_ids),
        "complete_source_items": len(complete_ids),
        "incomplete_source_items": len(incomplete_ids),
        "duplicate_item_condition_pairs": len(duplicate_ids),
        "matched_metadata_rows": matched_rows,
        "matrix_rows": 0 if matrix is None else int(len(matrix)),
        "vector_dim": (
            None if matrix is None or matrix.ndim != 2 else int(matrix.shape[1])
        ),
    }
    return matrix, audit


def _row_normalize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms <= 0):
        raise ValueError("Paired-residual estimator encountered a zero residual")
    return (matrix / norms).astype(np.float32)


def _normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if norm <= 0:
        raise ValueError("Paired-residual estimator produced a zero direction")
    return (vector / norm).astype(np.float32)


def _pc1(matrix: np.ndarray) -> np.ndarray:
    centered = np.asarray(matrix, dtype=np.float32)
    centered = centered - centered.mean(axis=0, keepdims=True)
    if not np.any(centered):
        raise ValueError("Cannot estimate lexical PC1 from a constant matrix")
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    return _normalize(vh[0])


def paired_residual_mean_aware_bundle(
    vectors: np.ndarray,
    metadata: list[dict[str, Any]],
    subset_ids: set[str],
    layer_id: int,
) -> tuple[
    dict[str, np.ndarray],
    dict[str, dict[str, float]],
    dict[str, np.ndarray],
    dict[str, Any],
]:
    """Estimate paired stress/control axes and lexical-centroid offsets.

    The primary direction is the normalized mean of unit within-item,
    within-order ``stress - lexical`` residuals.  The preserve control is
    defined analogously.  The lexical control remains the centered pooled PC1
    of lexical states.  Every intervention is centered at the discovery
    lexical centroid from the matching option order, avoiding origin-based
    removal of a direction estimated from centered data.
    """

    condition_names = {
        "stress": {
            "original": "structured_stress_original",
            "swapped": "structured_stress_swapped",
        },
        "preserve": {
            "original": "preserve_original",
            "swapped": "preserve_swapped",
        },
        "lexical": {
            "original": "lexical_original",
            "swapped": "lexical_swapped",
        },
    }
    reverse = {
        condition: (family, order)
        for family, by_order in condition_names.items()
        for order, condition in by_order.items()
    }
    grouped: dict[str, dict[str, dict[str, list[np.ndarray]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    matched_rows = 0
    for row in metadata:
        subset_id = str(row.get("subset_id"))
        condition = str(row.get("condition_name"))
        if (
            subset_id not in subset_ids
            or condition not in reverse
            or int(row.get("layer_id", -1)) != int(layer_id)
        ):
            continue
        family, order = reverse[condition]
        grouped[subset_id][family][order].append(
            np.asarray(vectors[int(row["vector_index"])], dtype=np.float32)
        )
        matched_rows += 1

    complete_ids = sorted(
        subset_id
        for subset_id in subset_ids
        if subset_id in grouped
        and all(
            len(grouped[subset_id][family].get(order, [])) == 1
            for family in condition_names
            for order in ORDER_NAMES
        )
    )
    duplicate_ids = sorted(
        subset_id
        for subset_id, by_family in grouped.items()
        if any(
            len(by_family[family].get(order, [])) > 1
            for family in condition_names
            for order in ORDER_NAMES
        )
    )
    if len(complete_ids) != len(subset_ids) or duplicate_ids:
        incomplete = sorted(subset_ids - set(complete_ids))
        raise ValueError(
            "paired_residual_mean_aware requires exactly one vector for all "
            "six family/order cells per discovery item; "
            f"incomplete_examples={incomplete[:5]}, "
            f"duplicate_examples={duplicate_ids[:5]}"
        )

    matrices: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
    for family in condition_names:
        for order in ORDER_NAMES:
            matrices[family][order] = np.vstack(
                [grouped[item][family][order][0] for item in complete_ids]
            ).astype(np.float32)

    stress_residuals = {
        order: matrices["stress"][order] - matrices["lexical"][order]
        for order in ORDER_NAMES
    }
    preserve_residuals = {
        order: matrices["preserve"][order] - matrices["lexical"][order]
        for order in ORDER_NAMES
    }
    stress_units = np.vstack(
        [_row_normalize(stress_residuals[order]) for order in ORDER_NAMES]
    )
    preserve_units = np.vstack(
        [_row_normalize(preserve_residuals[order]) for order in ORDER_NAMES]
    )
    lexical_pooled = np.vstack(
        [matrices["lexical"][order] for order in ORDER_NAMES]
    )
    directions = {
        "stress_pc1": _normalize(stress_units.mean(axis=0)),
        "preserve_pc1": _normalize(preserve_units.mean(axis=0)),
        "lexical_pc1": _pc1(lexical_pooled),
    }
    lexical_centers = {
        order: matrices["lexical"][order].mean(axis=0).astype(np.float32)
        for order in ORDER_NAMES
    }
    offsets = {
        direction_type: {
            order: float(np.dot(lexical_centers[order], direction))
            for order in ORDER_NAMES
        }
        for direction_type, direction in directions.items()
    }

    residual_alignment: dict[str, dict[str, float]] = {}
    for label, residuals, direction_type in (
        ("stress_minus_lexical", stress_residuals, "stress_pc1"),
        ("preserve_minus_lexical", preserve_residuals, "preserve_pc1"),
    ):
        direction = directions[direction_type]
        values = np.concatenate(
            [_row_normalize(residuals[order]) @ direction for order in ORDER_NAMES]
        )
        residual_alignment[label] = {
            "mean_cosine": float(np.mean(values)),
            "fraction_positive": float(np.mean(values > 0)),
        }
    audit = {
        "direction_estimator": "paired_residual_mean_aware",
        "layer": int(layer_id),
        "requested_source_items": len(subset_ids),
        "complete_source_items": len(complete_ids),
        "matched_metadata_rows": matched_rows,
        "vector_dim": int(next(iter(directions.values())).shape[0]),
        "primary_definition": (
            "normalized mean of unit within-item, within-order "
            "stress-minus-lexical residuals"
        ),
        "preserve_control_definition": (
            "normalized mean of unit within-item, within-order "
            "preserve-minus-lexical residuals"
        ),
        "lexical_control_definition": "centered pooled lexical-state PC1",
        "projection_center_definition": (
            "matching-order discovery lexical centroid, shared across directions"
        ),
        "residual_alignment": residual_alignment,
    }
    return directions, offsets, lexical_centers, audit
