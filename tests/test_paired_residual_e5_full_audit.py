from __future__ import annotations

import importlib.util
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "audit_paired_residual_e5_full.py"
)
SPEC = importlib.util.spec_from_file_location("paired_audit", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def synthetic_rows() -> list[dict[str, object]]:
    rows = []
    for item in range(20):
        for order in ("original", "swapped"):
            for alpha in (0.0, 0.5, 1.0):
                for direction, damage in (
                    ("stress_pc1", 2.0),
                    ("preserve_pc1", 0.5),
                    ("lexical_pc1", 0.8),
                    ("random", 0.0),
                    ("preserve_pc1_energy_matched", 0.4),
                    ("lexical_pc1_energy_matched", 0.7),
                    ("random_energy_matched", 0.1),
                ):
                    energy_matched = direction.endswith("_energy_matched")
                    removed_norm = (
                        alpha * 2.0
                        if direction == "stress_pc1" or energy_matched
                        else alpha * damage
                    )
                    rows.append(
                        {
                            "subset_id": f"item-{item}",
                            "image_id": f"image-{item // 2}",
                            "condition_name": f"structured_stress_{order}",
                            "stress_type": ("attribute", "object")[item % 2],
                            "alpha": alpha,
                            "direction_type": direction,
                            "delta_expected_margin": -alpha * damage,
                            "baseline_expected_margin": 10.0,
                            "changed_choice": False,
                            "removed_vector_norm": removed_norm,
                            "relative_removed_vector_norm": removed_norm / 10.0,
                            "projection_center": (
                                f"discovery_lexical_centroid_{order}"
                            ),
                        }
                    )
    return rows


def test_inference_passes_with_clustered_positive_contrasts() -> None:
    rows = MODULE.filter_scope(
        synthetic_rows(), alpha=1.0, order="original"
    )
    effects, contrasts, status = MODULE.infer_scope(
        rows,
        scope="order_dose",
        group="overall",
        order="original",
        alpha=1.0,
        iterations=200,
        seed=42,
    )
    assert status == "PASS"
    stress = next(row for row in effects if row["direction_type"] == "stress_pc1")
    assert stress["mean_margin_damage"] == 2.0
    assert stress["n_image_clusters"] == 10
    assert all(row["image_cluster_ci_low_95"] > 0 for row in contrasts)


def test_calibration_reports_orders() -> None:
    rows = MODULE.calibration_rows(
        synthetic_rows(), alpha=1.0, iterations=100, seed=42
    )
    assert [row["evaluation_order"] for row in rows] == list(MODULE.ORDERS)
    overall = rows[0]
    assert overall["ratio_of_mean_damage_to_mean_baseline"] == 0.2
    assert overall["choice_flip_rate"] == 0.0


def test_energy_matched_controls_have_equal_removed_norm() -> None:
    rows = MODULE.filter_scope(
        synthetic_rows(), alpha=1.0, order="swapped"
    )
    contrasts, status = MODULE.infer_energy_matched_scope(
        rows,
        order="swapped",
        alpha=1.0,
        iterations=100,
        seed=42,
    )
    assert status == "PASS"
    assert len(contrasts) == 3
    assert all(
        row["max_abs_stress_minus_control_removed_norm"] == 0.0
        for row in contrasts
    )
    assert all(row["image_cluster_ci_low_95"] > 0 for row in contrasts)


def test_energy_summary_reports_relative_removed_norm() -> None:
    summary = MODULE.intervention_energy_rows(
        synthetic_rows(), iterations=50, seed=42
    )
    row = next(
        row
        for row in summary
        if row["evaluation_order"] == "overall"
        and row["alpha"] == 1.0
        and row["direction_type"] == "stress_pc1"
    )
    assert row["mean_removed_vector_norm"] == 2.0
    assert abs(row["mean_relative_removed_vector_norm"] - 0.2) < 1e-12
