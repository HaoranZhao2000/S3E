from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "release_tools" / "compute_public_preserve_anchor_delta_lex.py"
SPEC = importlib.util.spec_from_file_location("compute_public_preserve_anchor_delta_lex", SCRIPT)
module = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = module
SPEC.loader.exec_module(module)


def test_layer_parser_supports_explicit_inclusive_ranges() -> None:
    assert module.parse_int_csv("3,5-7") == {3, 5, 6, 7}


def make_model_dir(tmp_path: Path) -> Path:
    model_dir = tmp_path / "e4"
    model_dir.mkdir()
    vectors = []
    metadata = []
    conditions = {
        "structured_stress_original": ([0.0, 1.0], [0.0, 1.0]),
        "structured_stress_swapped": ([-1.0, 0.0], [0.0, 1.0]),
        "preserve_original": ([1.0, 0.0], [1.0, 0.0]),
        "preserve_swapped": ([1.0, 0.0], [1.0, 0.0]),
        "lexical_original": ([1.0, 0.0], [-1.0, 0.0]),
        "lexical_swapped": ([0.0, 1.0], [-1.0, 0.0]),
    }
    for item_index, subset_id in enumerate(("positive_item", "negative_item")):
        for condition, item_vectors in conditions.items():
            vector_index = len(vectors)
            vectors.append(item_vectors[item_index])
            metadata.append(
                {
                    "subset_id": subset_id,
                    "layer_id": 3,
                    "condition_name": condition,
                    "vector_index": vector_index,
                    "behavior_group": "strict_correct",
                    "model_alias": "synthetic",
                    "source": "synthetic_source",
                    "stress_type": "relation",
                    "config_hash": "hash",
                    "prompt_version": "test",
                }
            )
    np.save(model_dir / "decision_state_vectors.npy", np.asarray(vectors, dtype=np.float32))
    with (model_dir / "decision_state_metadata.jsonl").open("w", encoding="utf-8") as handle:
        for row in metadata:
            handle.write(json.dumps(row) + "\n")
    return model_dir


def test_paired_geometry_and_definition_marker(tmp_path: Path) -> None:
    model_dir = make_model_dir(tmp_path)
    output_dir = tmp_path / "output"
    manifest = module.run_export(
        model_dir,
        output_dir,
        layers={3},
        behavior_groups={"strict_correct"},
        bootstrap_iterations=100,
        seed=7,
        block_size=1,
    )

    assert manifest["paper_preserve_anchored_estimand"] is True
    assert manifest["metric_name"] == "preserve_anchor_stress_minus_lexical"
    assert manifest["n_item_rows"] == 2

    import csv

    with (output_dir / "preserve_anchor_item_scores.csv").open(encoding="utf-8") as handle:
        item_rows = list(csv.DictReader(handle))
    actual = {
        row["subset_id"]: float(row["preserve_anchor_delta_paired_mean"])
        for row in item_rows
    }
    assert actual == {"negative_item": -1.0, "positive_item": 1.0}

    with (output_dir / "preserve_anchor_summary.csv").open(encoding="utf-8") as handle:
        summaries = list(csv.DictReader(handle))
    overall = next(row for row in summaries if row["scope"] == "overall")
    assert float(overall["mean_preserve_anchor_delta_paired"]) == 0.0
    assert float(overall["pct_items_delta_gt_0"]) == 0.5
    assert "paper's fixed-band structural analysis" in (
        output_dir / "preserve_anchor_report.md"
    ).read_text(encoding="utf-8")


def test_incomplete_pair_is_audited_and_skipped(tmp_path: Path) -> None:
    model_dir = make_model_dir(tmp_path)
    metadata_path = model_dir / "decision_state_metadata.jsonl"
    rows = [json.loads(line) for line in metadata_path.read_text(encoding="utf-8").splitlines()]
    rows = [
        row
        for row in rows
        if not (
            row["subset_id"] == "negative_item"
            and row["condition_name"] == "lexical_swapped"
        )
    ]
    metadata_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    selected, audit = module.load_selected_metadata(
        metadata_path,
        layers={3},
        behavior_groups={"strict_correct"},
    )
    vectors = np.load(model_dir / "decision_state_vectors.npy", mmap_mode="r")
    item_rows = module.build_item_rows(vectors, selected, block_size=2)

    assert audit["complete_sample_layer_groups"] == 1
    assert audit["incomplete_sample_layer_groups"] == 1
    assert audit["missing_condition_group_counts"] == {"lexical_swapped": 1}
    assert [row["subset_id"] for row in item_rows] == ["positive_item"]


def test_layer_mean_averages_within_item_before_summary(tmp_path: Path) -> None:
    model_dir = make_model_dir(tmp_path)
    selected, _ = module.load_selected_metadata(
        model_dir / "decision_state_metadata.jsonl",
        layers={3},
        behavior_groups={"strict_correct"},
    )
    vectors = np.load(model_dir / "decision_state_vectors.npy", mmap_mode="r")
    layer_three_rows = module.build_item_rows(vectors, selected, block_size=2)
    layer_four_rows = []
    for row in layer_three_rows:
        copied = dict(row)
        copied["layer_id"] = 4
        copied["preserve_anchor_delta_paired_mean"] += 2.0
        layer_four_rows.append(copied)

    layer_mean_rows, audit = module.build_layer_mean_item_rows(
        layer_three_rows + layer_four_rows,
        required_layers={3, 4},
    )
    actual = {
        row["subset_id"]: row["preserve_anchor_delta_paired_mean"]
        for row in layer_mean_rows
    }
    assert actual == {"negative_item": 0.0, "positive_item": 2.0}
    assert audit["complete_items"] == 2
    assert audit["incomplete_items"] == 0
