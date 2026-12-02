from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "audit_review_followup_robustness.py"
)
SPEC = importlib.util.spec_from_file_location("review_followup", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_cluster_bootstrap_uses_unique_images() -> None:
    values = np.asarray([1.0, 3.0, 2.0])
    clusters = np.asarray(["a", "a", "b"], dtype=object)
    point, low, high = MODULE.cluster_bootstrap(
        values,
        clusters,
        MODULE.weighted_mean,
        iterations=200,
        seed=3,
    )
    assert point == 2.0
    assert low <= point <= high


def test_margin_audit_and_overlap(tmp_path: Path) -> None:
    structural = []
    image_by_id = {}
    margins = {}
    selected_metadata = []
    vector_rows = []
    vector_index = 0
    rng = np.random.default_rng(7)
    for index in range(24):
        subset_id = f"item_{index:03d}"
        image_id = f"image_{index // 2:03d}"
        delta_original = 0.1 + index * 0.001
        delta_swapped = 0.12 + index * 0.001
        structural.append(
            {
                "subset_id": subset_id,
                "stress_type": ("attribute", "object", "relation")[index % 3],
                "delta_original": delta_original,
                "delta_swapped": delta_swapped,
                "delta_balanced": 0.5 * (delta_original + delta_swapped),
            }
        )
        image_by_id[subset_id] = image_id
        margins[subset_id] = {
            "original": 1.0 + index,
            "swapped": 2.0 + index,
        }
        for family_index, (family, conditions) in enumerate(MODULE.FAMILIES.items()):
            for order_index, (order, condition) in enumerate(
                zip(MODULE.ORDERS, conditions)
            ):
                base = np.zeros(8, dtype=np.float32)
                base[family_index] = 2.0
                base[4] = float(order_index) * 1.5
                base[5:] = rng.normal(size=3)
                vector_rows.append(base)
                selected_metadata.append(
                    {
                        "subset_id": subset_id,
                        "image_id": image_id,
                        "stress_type": structural[-1]["stress_type"],
                        "family": family,
                        "order": order,
                        "condition_name": condition,
                        "vector_index": vector_index,
                    }
                )
                vector_index += 1
    correlations, quartiles, regression, audit = MODULE.run_margin_audit(
        structural,
        image_by_id,
        margins,
        iterations=100,
        seed=42,
    )
    assert audit["complete_items"] == 24
    assert len(correlations) == 8
    assert len(quartiles) == 4
    assert {row["term"] for row in regression} >= {"intercept", "margin_z"}

    vector_path = tmp_path / "vectors.npy"
    np.save(vector_path, np.asarray(vector_rows))
    overlaps, overlap_audit = MODULE.run_overlap_audit(
        vector_path,
        selected_metadata,
        {row["subset_id"] for row in structural},
        target_layer=3,
        discovery_fraction=0.8,
        seed=42,
    )
    assert overlap_audit["complete_discovery_items"] > 0
    assert len(overlaps) == 3 * 9
    assert all(0.0 <= row["absolute_cosine"] <= 1.0 for row in overlaps)


def test_structural_reader(tmp_path: Path) -> None:
    path = tmp_path / "scores.csv"
    fields = [
        "subset_id",
        "stress_type",
        "preserve_anchor_delta_original",
        "preserve_anchor_delta_swapped",
        "preserve_anchor_delta_paired_mean",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow(
            {
                "subset_id": "x",
                "stress_type": "attribute",
                "preserve_anchor_delta_original": 0.1,
                "preserve_anchor_delta_swapped": 0.2,
                "preserve_anchor_delta_paired_mean": 0.15,
            }
        )
    rows, ids = MODULE.structural_items(path)
    assert ids == {"x"}
    assert rows[0]["delta_balanced"] == 0.15
