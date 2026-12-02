from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "release_tools" / "audit_preserve_anchor_order_and_scaling.py"
SPEC = importlib.util.spec_from_file_location("audit_preserve_anchor_order_and_scaling", SCRIPT)
module = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = module
SPEC.loader.exec_module(module)


def write_input(path: Path, rows: list[dict[str, object]]) -> None:
    fields = [
        "subset_id",
        "source",
        "stress_type",
        "preserve_anchor_delta_original",
        "preserve_anchor_delta_swapped",
        "preserve_anchor_delta_paired_mean",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def row(subset_id: str, original: float, swapped: float) -> dict[str, object]:
    return {
        "subset_id": subset_id,
        "source": "sugarcrepe",
        "stress_type": "relation",
        "preserve_anchor_delta_original": original,
        "preserve_anchor_delta_swapped": swapped,
        "preserve_anchor_delta_paired_mean": 0.5 * (original + swapped),
    }


def test_order_summary_and_matched_contrast(tmp_path: Path) -> None:
    model_a = tmp_path / "a.csv"
    model_b = tmp_path / "b.csv"
    write_input(model_a, [row("one", 1.0, 3.0), row("two", 1.0, 1.0), row("a_only", 4.0, 4.0)])
    write_input(model_b, [row("one", 2.0, 5.0), row("two", 0.0, 2.0), row("b_only", 5.0, 5.0)])

    output_dir = tmp_path / "output"
    manifest = module.run_audit(
        [("a", model_a), ("b", model_b)],
        output_dir,
        contrast_specs=[("a", "b")],
        bootstrap_iterations=100,
        seed=7,
    )
    assert manifest["matched_counts"] == {"a:b": 2}

    with (output_dir / "per_model_order_summary.csv").open(encoding="utf-8") as handle:
        model_rows = list(csv.DictReader(handle))
    a_overall = next(
        item for item in model_rows if item["model_alias"] == "a" and item["scope"] == "overall"
    )
    assert float(a_overall["mean_delta_original"]) == 2.0
    assert float(a_overall["mean_delta_swapped"]) == 8.0 / 3.0
    assert float(a_overall["pct_items_both_orders_gt_0"]) == 1.0

    with (output_dir / "matched_model_contrasts.csv").open(encoding="utf-8") as handle:
        contrast_rows = list(csv.DictReader(handle))
    overall = next(item for item in contrast_rows if item["scope"] == "overall")
    assert int(overall["n_matched_items"]) == 2
    assert float(overall["mean_b_minus_a_original"]) == 0.0
    assert float(overall["mean_b_minus_a_swapped"]) == 1.5
    assert float(overall["mean_b_minus_a_order_balanced"]) == 0.75
    assert float(overall["mean_b_minus_a_order_interaction"]) == 1.5


def test_stored_paired_mean_is_validated(tmp_path: Path) -> None:
    bad = tmp_path / "bad.csv"
    bad_row = row("one", 1.0, 3.0)
    bad_row["preserve_anchor_delta_paired_mean"] = 99.0
    write_input(bad, [bad_row])

    try:
        module.read_model_rows(bad, alias="bad")
    except ValueError as exc:
        assert "paired mean mismatch" in str(exc)
    else:
        raise AssertionError("expected paired mean validation to fail")
