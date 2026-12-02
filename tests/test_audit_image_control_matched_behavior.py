from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "release_tools" / "audit_image_control_matched_behavior.py"
SPEC = importlib.util.spec_from_file_location(
    "audit_image_control_matched_behavior", SCRIPT
)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def write_metadata(
    path: Path,
    margins: dict[str, tuple[float, float]],
    *,
    layers: int = 2,
    behavior_group: str = "both_wrong",
) -> None:
    rows = []
    for subset_id, (original_margin, swapped_margin) in margins.items():
        for layer in range(layers):
            rows.extend(
                [
                    {
                        "subset_id": subset_id,
                        "condition_name": "structured_stress_original",
                        "expected_choice": "A",
                        "logit_A": original_margin,
                        "logit_B": 0.0,
                        "layer_id": layer,
                        "behavior_group": behavior_group,
                        "prompt_hash": f"{subset_id}-original",
                        "caption_A": "positive",
                        "caption_B": "stress",
                    },
                    {
                        "subset_id": subset_id,
                        "condition_name": "structured_stress_swapped",
                        "expected_choice": "B",
                        "logit_A": 0.0,
                        "logit_B": swapped_margin,
                        "layer_id": layer,
                        "behavior_group": behavior_group,
                        "prompt_hash": f"{subset_id}-swapped",
                        "caption_A": "stress",
                        "caption_B": "positive",
                    },
                    {
                        "subset_id": subset_id,
                        "condition_name": "preserve_original",
                        "logit_A": 999.0,
                        "logit_B": -999.0,
                        "layer_id": layer,
                    },
                ]
            )
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )


def write_scores(path: Path, values: dict[str, float]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["subset_id", MODULE.VALUE_FIELD],
        )
        writer.writeheader()
        for subset_id, value in values.items():
            writer.writerow({"subset_id": subset_id, MODULE.VALUE_FIELD: value})


def test_run_audit_recomputes_behavior_and_matches_all_three(tmp_path: Path) -> None:
    metadata_paths = {
        label: tmp_path / f"{label}.jsonl" for label in MODULE.IMAGE_CONDITIONS
    }
    # x and y pass aligned, only x passes blank, x and z pass shuffled.
    write_metadata(metadata_paths["aligned"], {"x": (2, 3), "y": (1, 1), "z": (-1, 1)})
    write_metadata(metadata_paths["blank"], {"x": (1, 1), "y": (1, -1), "z": (1, 0)})
    write_metadata(metadata_paths["shuffled"], {"x": (4, 2), "y": (-1, 1), "z": (1, 1)})

    score_paths = {
        label: tmp_path / f"{label}.csv" for label in MODULE.IMAGE_CONDITIONS
    }
    write_scores(score_paths["aligned"], {"x": 5.0, "y": 100.0, "z": 200.0})
    write_scores(score_paths["blank"], {"x": 2.0, "y": -100.0, "z": -200.0})
    write_scores(score_paths["shuffled"], {"x": 1.0, "y": -300.0, "z": -400.0})

    output_dir = tmp_path / "out"
    manifest = MODULE.run_audit(
        metadata_paths=metadata_paths,
        score_paths=score_paths,
        output_dir=output_dir,
        bootstrap_iterations=100,
        seed=42,
    )

    assert manifest["n_three_condition_strict_correct"] == 1
    assert manifest["three_condition_strict_correct_ids"] == ["x"]
    assert manifest["behavior"]["aligned"]["n_strict_correct"] == 2
    assert manifest["behavior"]["blank"]["n_strict_correct"] == 1
    assert manifest["behavior"]["shuffled"]["n_strict_correct"] == 2
    assert [row["mean_paired_difference"] for row in manifest["contrasts"]] == [
        3.0,
        4.0,
        1.0,
    ]
    assert (output_dir / "matched_behavior_audit.json").is_file()
    assert (output_dir / "matched_behavior_report.md").is_file()
    assert (output_dir / "matched_behavior_contrasts.csv").is_file()
    assert (output_dir / "matched_strict_correct_ids.csv").is_file()


def test_missing_expected_choice_is_inferred_from_exact_condition(tmp_path: Path) -> None:
    path = tmp_path / "metadata.jsonl"
    rows = []
    for layer in range(2):
        rows.extend(
            [
                {
                    "subset_id": "x",
                    "condition_name": "structured_stress_original",
                    "logit_A": 2.0,
                    "logit_B": 1.0,
                    "layer_id": layer,
                },
                {
                    "subset_id": "x",
                    "condition_name": "structured_stress_swapped",
                    "logit_A": 1.0,
                    "logit_B": 2.0,
                    "layer_id": layer,
                },
            ]
        )
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    audit = MODULE.load_behavior_from_metadata(path, "aligned")
    assert audit["strict_correct_ids"] == {"x"}


def test_inconsistent_repeated_layer_logits_fail_loudly(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    write_metadata(path, {"x": (1.0, 1.0)})
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    second_original = next(
        row
        for row in rows
        if row["condition_name"] == "structured_stress_original"
        and row["layer_id"] == 1
    )
    second_original["logit_A"] = 2.0
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Inconsistent repeated layer rows"):
        MODULE.load_behavior_from_metadata(path, "aligned")


def test_expected_choice_conflict_fails_loudly(tmp_path: Path) -> None:
    path = tmp_path / "bad_choice.jsonl"
    write_metadata(path, {"x": (1.0, 1.0)}, layers=1)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows[0]["expected_choice"] = "B"
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="expected_choice conflicts"):
        MODULE.load_behavior_from_metadata(path, "aligned")


def test_cross_image_prompt_mismatch_fails_loudly(tmp_path: Path) -> None:
    metadata_paths = {
        label: tmp_path / f"{label}.jsonl" for label in MODULE.IMAGE_CONDITIONS
    }
    for path in metadata_paths.values():
        write_metadata(path, {"x": (1.0, 1.0)}, layers=1)
    rows = [
        json.loads(line)
        for line in metadata_paths["shuffled"].read_text(encoding="utf-8").splitlines()
    ]
    rows[0]["caption_B"] = "different stress caption"
    metadata_paths["shuffled"].write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    score_paths = {
        label: tmp_path / f"{label}.csv" for label in MODULE.IMAGE_CONDITIONS
    }
    for path in score_paths.values():
        write_scores(path, {"x": 1.0})
    with pytest.raises(ValueError, match="prompts are not matched"):
        MODULE.run_audit(
            metadata_paths=metadata_paths,
            score_paths=score_paths,
            output_dir=tmp_path / "out",
            bootstrap_iterations=20,
            seed=42,
        )


def test_pairwise_cohorts_do_not_require_unrelated_third_control(
    tmp_path: Path,
) -> None:
    metadata_paths = {
        label: tmp_path / f"{label}.jsonl" for label in MODULE.IMAGE_CONDITIONS
    }
    write_metadata(metadata_paths["aligned"], {"x": (1, 1), "y": (1, 1)})
    write_metadata(metadata_paths["blank"], {"x": (1, 1), "y": (1, 1)})
    write_metadata(metadata_paths["shuffled"], {"x": (1, 1), "y": (-1, 1)})
    score_paths = {
        label: tmp_path / f"{label}.csv" for label in MODULE.IMAGE_CONDITIONS
    }
    write_scores(score_paths["aligned"], {"x": 3.0, "y": 5.0})
    write_scores(score_paths["blank"], {"x": 1.0, "y": 2.0})
    write_scores(score_paths["shuffled"], {"x": 0.0, "y": 0.0})
    manifest = MODULE.run_audit(
        metadata_paths=metadata_paths,
        score_paths=score_paths,
        output_dir=tmp_path / "out",
        bootstrap_iterations=20,
        seed=42,
    )
    pairwise = {
        row["contrast"]: row for row in manifest["pairwise_strict_contrasts"]
    }
    three_way = {
        row["contrast"]: row for row in manifest["three_way_strict_contrasts"]
    }
    assert pairwise["aligned_minus_blank"]["n_matched_items"] == 2
    assert three_way["aligned_minus_blank"]["n_matched_items"] == 1
