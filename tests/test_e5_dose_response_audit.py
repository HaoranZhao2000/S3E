from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from audit_e5_dose_response_and_stress_types import audit  # noqa: E402


class DoseResponseAuditTests(unittest.TestCase):
    def test_item_level_averaging_and_category_decisions(self) -> None:
        rows = []
        for item_index in range(30):
            subset_id = f"item-{item_index}"
            stress_type = ("attribute", "object", "relation")[item_index % 3]
            for alpha in (0.0, 0.5, 1.0):
                for order in ("original", "swapped"):
                    for direction, full_delta in (
                        ("stress_pc1", -10.0),
                        ("preserve_pc1", -2.0),
                        ("lexical_pc1", 1.0),
                    ):
                        rows.append(
                            {
                                "subset_id": subset_id,
                                "stress_type": stress_type,
                                "condition_name": f"structured_stress_{order}",
                                "direction_type": direction,
                                "alpha": alpha,
                                "delta_expected_margin": alpha * full_delta,
                                "changed_choice": False,
                            }
                        )
                    for random_index in range(3):
                        rows.append(
                            {
                                "subset_id": subset_id,
                                "stress_type": stress_type,
                                "condition_name": f"structured_stress_{order}",
                                "direction_type": "random",
                                "direction_id": f"random-{random_index}",
                                "alpha": alpha,
                                "delta_expected_margin": 0.0,
                                "changed_choice": False,
                            }
                        )
        result = audit(rows, iterations=200, seed=42)
        self.assertTrue(result["stress_damage_monotonic_over_positive_alphas"])
        self.assertEqual(result["dose_decisions"]["0.0"], "NOOP")
        self.assertEqual(result["dose_decisions"]["0.5"], "PASS")
        self.assertEqual(result["dose_decisions"]["1.0"], "PASS")
        self.assertEqual(
            result["stress_type_decisions"]["attribute"]["1.0"],
            "PASS",
        )
        stress_full = next(
            row
            for row in result["dose_effects"]
            if row["alpha"] == 1.0 and row["direction_type"] == "stress_pc1"
        )
        self.assertEqual(stress_full["n_source_items"], 30)
        self.assertAlmostEqual(stress_full["mean_margin_damage"], 10.0)


if __name__ == "__main__":
    unittest.main()
