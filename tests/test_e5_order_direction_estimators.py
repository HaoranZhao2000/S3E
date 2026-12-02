from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from e5_order_direction_estimators import (  # noqa: E402
    direction_estimation_matrix,
    matching_order_direction_matrix,
    paired_residual_mean_aware_bundle,
)
from run_s3e_e4_layer_direction_structure import pc1_direction, vector_groups  # noqa: E402
from run_s3e_e5_order_direction_audit import isolated_output_dir  # noqa: E402
from run_s3e_e5_heldout_direction_intervention import heldout_inference  # noqa: E402
from run_s3e_e5_heldout_direction_intervention import (  # noqa: E402
    add_energy_matched_control_directions,
    split_records,
)
from run_s3e_e5_layer_direction_intervention import (  # noqa: E402
    projection_remove,
    projection_remove_energy_matched,
    prompt_rows_for_direction,
)


class DirectionEstimatorTests(unittest.TestCase):
    def setUp(self) -> None:
        # The large y offset is pure option order.  The x coordinate varies by
        # item and is the order-invariant source-item structure.
        rows = []
        vectors = []
        x_values = (-3.0, -1.0, 1.0, 3.0)
        for item_index, x_value in enumerate(x_values):
            subset_id = f"item-{item_index}"
            for condition, order_offset in (
                ("structured_stress_original", 10.0),
                ("structured_stress_swapped", -10.0),
            ):
                vector_index = len(vectors)
                vectors.append([x_value, order_offset])
                rows.append(
                    {
                        "subset_id": subset_id,
                        "condition_name": condition,
                        "layer_id": 7,
                        "vector_index": vector_index,
                    }
                )
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.metadata = rows
        self.ids = {f"item-{index}" for index in range(4)}

    def test_pooled_current_exactly_matches_existing_matrix(self) -> None:
        expected = vector_groups(
            self.vectors,
            self.metadata,
            self.ids,
            "structured_stress",
            7,
        )
        actual, audit = direction_estimation_matrix(
            self.vectors,
            self.metadata,
            self.ids,
            "structured_stress",
            7,
            "pooled_current",
        )
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(audit["matrix_rows"], 8)

    def test_order_balancing_removes_pure_order_axis(self) -> None:
        matrix, audit = direction_estimation_matrix(
            self.vectors,
            self.metadata,
            self.ids,
            "structured_stress",
            7,
            "order_balanced",
        )
        direction = pc1_direction(matrix)
        self.assertGreater(abs(float(direction[0])), 0.999)
        self.assertLess(abs(float(direction[1])), 1e-6)
        self.assertEqual(audit["complete_order_pairs"], 4)
        self.assertEqual(audit["matrix_rows"], 4)

    def test_order_residualization_removes_condition_means(self) -> None:
        matrix, audit = direction_estimation_matrix(
            self.vectors,
            self.metadata,
            self.ids,
            "structured_stress",
            7,
            "order_residualized",
        )
        direction = pc1_direction(matrix)
        self.assertGreater(abs(float(direction[0])), 0.999)
        self.assertLess(abs(float(direction[1])), 1e-6)
        self.assertEqual(audit["matrix_rows"], 8)
        self.assertTrue(
            all(
                value < 1e-6
                for value in audit[
                    "order_mean_norms_after_residualization"
                ].values()
            )
        )

    def test_matching_order_returns_one_row_per_item(self) -> None:
        original, original_audit = matching_order_direction_matrix(
            self.vectors,
            self.metadata,
            self.ids,
            "structured_stress",
            7,
            "original",
        )
        swapped, swapped_audit = matching_order_direction_matrix(
            self.vectors,
            self.metadata,
            self.ids,
            "structured_stress",
            7,
            "swapped",
        )
        np.testing.assert_array_equal(
            original,
            np.asarray(
                [[-3.0, 10.0], [-1.0, 10.0], [1.0, 10.0], [3.0, 10.0]],
                dtype=np.float32,
            ),
        )
        np.testing.assert_array_equal(
            swapped,
            np.asarray(
                [[-3.0, -10.0], [-1.0, -10.0], [1.0, -10.0], [3.0, -10.0]],
                dtype=np.float32,
            ),
        )
        self.assertEqual(original_audit["matrix_rows"], 4)
        self.assertEqual(swapped_audit["matching_order"], "swapped")

    def test_matching_order_fails_on_incomplete_items(self) -> None:
        with self.assertRaisesRegex(ValueError, "exactly one discovery vector"):
            matching_order_direction_matrix(
                self.vectors,
                self.metadata[:-1],
                self.ids,
                "structured_stress",
                7,
                "swapped",
            )

    def test_balanced_estimators_fail_on_incomplete_items(self) -> None:
        metadata = self.metadata[:-1]
        with self.assertRaisesRegex(ValueError, "exactly one vector"):
            direction_estimation_matrix(
                self.vectors,
                metadata,
                self.ids,
                "structured_stress",
                7,
                "order_balanced",
            )

    def test_balanced_estimators_fail_on_duplicate_rows(self) -> None:
        duplicate = dict(self.metadata[0])
        duplicate["vector_index"] = 0
        with self.assertRaisesRegex(ValueError, "exactly one vector"):
            direction_estimation_matrix(
                self.vectors,
                [*self.metadata, duplicate],
                self.ids,
                "structured_stress",
                7,
                "order_residualized",
            )

    def test_audit_output_is_sibling_of_confirmatory_output(self) -> None:
        base = Path("/runs/model/e5_heldout_direction_intervention/qwen3vl_8b")
        actual = isolated_output_dir(base, "order_balanced")
        self.assertEqual(
            actual,
            Path(
                "/runs/model/e5_heldout_order_direction_audit/"
                "qwen3vl_8b/order_balanced"
            ),
        )
        self.assertNotEqual(actual, base)

    def test_image_grouped_split_has_no_image_overlap(self) -> None:
        records = [
            {
                "subset_id": f"item-{image}-{variant}",
                "image_id": f"image-{image}",
            }
            for image in range(30)
            for variant in range(3)
        ]
        discovery, evaluation = split_records(
            records,
            seed=42,
            discovery_fraction=0.8,
            group_key="image_id",
        )
        discovery_images = {row["image_id"] for row in discovery}
        evaluation_images = {row["image_id"] for row in evaluation}
        self.assertFalse(discovery_images & evaluation_images)
        self.assertEqual(len(discovery) + len(evaluation), len(records))

    def test_image_grouped_split_rejects_missing_image_id(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-empty 'image_id'"):
            split_records(
                [{"subset_id": "item-1", "image_id": ""}],
                seed=42,
                discovery_fraction=0.8,
                group_key="image_id",
            )

    def test_noop_safety_reads_changed_choice_field(self) -> None:
        rows = []
        for index in range(20):
            subset_id = f"item-{index}"
            for direction, delta in (
                ("stress_pc1", -10.0),
                ("preserve_pc1", -2.0),
                ("lexical_pc1", 1.0),
                ("random", 0.0),
            ):
                rows.append(
                    {
                        "subset_id": subset_id,
                        "direction_type": direction,
                        "alpha": 1.0,
                        "delta_expected_margin": delta,
                        "changed_choice": False,
                        "relative_norm_change": 0.01,
                    }
                )
            rows.append(
                {
                    "subset_id": subset_id,
                    "direction_type": "stress_pc1",
                    "alpha": 0.0,
                    "delta_expected_margin": 0.0,
                    "changed_choice": index == 0,
                    "relative_norm_change": None,
                }
            )
        _, _, status, audit = heldout_inference(
            rows, alpha=1.0, samples=100, seed=42, max_norm=0.3
        )
        self.assertEqual(status, "FAIL")
        self.assertGreater(audit["noop_choice_flip_rate"], 0.0)

    def test_matching_direction_is_applied_only_to_same_order(self) -> None:
        prompts = [
            {"condition_name": "structured_stress_original"},
            {"condition_name": "structured_stress_swapped"},
        ]
        matched = prompt_rows_for_direction(
            prompts,
            {
                "direction_id": "layer32_stress_pc1_original",
                "matching_order": "original",
            },
        )
        self.assertEqual(
            [row["condition_name"] for row in matched],
            ["structured_stress_original"],
        )
        self.assertIs(
            prompt_rows_for_direction(
                prompts,
                {"direction_id": "layer32_stress_pc1"},
            ),
            prompts,
        )

    def test_paired_residual_estimator_recovers_within_order_axes(self) -> None:
        vectors = []
        metadata = []
        ids = {f"paired-{index}" for index in range(4)}
        for item_index in range(4):
            subset_id = f"paired-{item_index}"
            for order, order_offset in (("original", 8.0), ("swapped", -8.0)):
                lexical = np.asarray(
                    [0.2 * item_index, order_offset, float(item_index - 1.5)],
                    dtype=np.float32,
                )
                values = {
                    f"lexical_{order}": lexical,
                    f"structured_stress_{order}": lexical
                    + np.asarray([2.0, 0.0, 0.0], dtype=np.float32),
                    f"preserve_{order}": lexical
                    + np.asarray([0.0, 3.0, 0.0], dtype=np.float32),
                }
                for condition, vector in values.items():
                    metadata.append(
                        {
                            "subset_id": subset_id,
                            "condition_name": condition,
                            "layer_id": 7,
                            "vector_index": len(vectors),
                        }
                    )
                    vectors.append(vector)
        directions, offsets, centers, audit = paired_residual_mean_aware_bundle(
            np.asarray(vectors, dtype=np.float32),
            metadata,
            ids,
            7,
        )
        self.assertGreater(abs(float(directions["stress_pc1"][0])), 0.999)
        self.assertGreater(abs(float(directions["preserve_pc1"][1])), 0.999)
        self.assertEqual(audit["complete_source_items"], 4)
        self.assertAlmostEqual(
            offsets["stress_pc1"]["original"],
            float(np.dot(centers["original"], directions["stress_pc1"])),
        )

    def test_mean_aware_projection_targets_offset_hyperplane(self) -> None:
        hidden = np.asarray([5.0, 2.0], dtype=np.float32)
        direction = np.asarray([1.0, 0.0], dtype=np.float32)
        result = projection_remove(
            hidden,
            direction,
            alpha=1.0,
            projection_offset=3.0,
        )
        np.testing.assert_allclose(result, np.asarray([3.0, 2.0]))

    def test_energy_matched_projection_uses_reference_magnitude(self) -> None:
        hidden = np.asarray([5.0, -2.0], dtype=np.float32)
        result = projection_remove_energy_matched(
            hidden,
            np.asarray([0.0, 1.0], dtype=np.float32),
            alpha=1.0,
            projection_offset=0.0,
            reference_direction=np.asarray([1.0, 0.0], dtype=np.float32),
            reference_projection_offset=3.0,
        )
        # The reference magnitude is |5 - 3| = 2.  The control coefficient is
        # negative, so the matched removal adds two units on the y axis.
        np.testing.assert_allclose(result, np.asarray([5.0, 0.0]))

    def test_energy_matched_direction_rows_reference_same_order_stress(self) -> None:
        rows = [
            {
                "direction_id": "stress-original",
                "direction_type": "stress_pc1",
                "matching_order": "original",
                "layer": 7,
                "projection_offset": 1.5,
            },
            {
                "direction_id": "preserve-original",
                "direction_type": "preserve_pc1",
                "matching_order": "original",
                "layer": 7,
                "projection_offset": -0.5,
            },
        ]
        directions = {
            "stress-original": np.asarray([1.0, 0.0], dtype=np.float32),
            "preserve-original": np.asarray([0.0, 1.0], dtype=np.float32),
        }
        expanded_rows, expanded_map = add_energy_matched_control_directions(
            rows, directions
        )
        matched = next(
            row
            for row in expanded_rows
            if row["direction_type"] == "preserve_pc1_energy_matched"
        )
        self.assertEqual(
            matched["energy_match_reference_direction_id"], "stress-original"
        )
        self.assertEqual(
            matched["energy_match_reference_projection_offset"], 1.5
        )
        np.testing.assert_array_equal(
            expanded_map[matched["direction_id"]],
            directions["preserve-original"],
        )


if __name__ == "__main__":
    unittest.main()
