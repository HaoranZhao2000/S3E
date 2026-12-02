#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import yaml


MODELS = {
    "qwen3vl_4b": {
        "id": "Qwen/Qwen3-VL-4B-Instruct",
        "family": "qwen3_vl",
        "datasets": {"sugarcrepe", "winoground"},
        "band": list(range(18, 36)),
    },
    "qwen3vl_8b": {
        "id": "Qwen/Qwen3-VL-8B-Instruct",
        "family": "qwen3_vl",
        "datasets": {"sugarcrepe", "winoground"},
        "band": list(range(18, 36)),
    },
    "gemma3_4b": {
        "id": "google/gemma-3-4b-it",
        "family": "gemma3",
        "datasets": {"sugarcrepe", "winoground"},
        "band": list(range(17, 34)),
    },
    "internvl3_8b": {
        "id": "OpenGVLab/InternVL3-8B-hf",
        "family": "internvl3",
        "datasets": {"sugarcrepe", "winoground"},
        "band": list(range(14, 28)),
    },
}

HELDOUT = {
    "qwen3vl_8b": {
        "candidates": [23, 31, 32],
        "discovery_fraction": 0.8,
        "evaluation_cap": 500,
    },
    "internvl3_8b": {
        "candidates": list(range(28)),
        "discovery_fraction": 0.8,
        "evaluation_cap": 500,
    },
}


def read_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def write_yaml(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")


def model_row(alias: str, template: dict) -> dict:
    spec = MODELS[alias]
    row = copy.deepcopy(template)
    row.update(
        {
            "model_alias": alias,
            "adapter_type": "generative_mllm",
            "model_name_or_path": spec["id"],
            "model_family": spec["family"],
            "enabled": True,
            "device": "cuda",
            "dtype": "bfloat16",
            "max_new_tokens": 4,
            "do_sample": False,
        }
    )
    return row


def configure(
    root: Path,
    alias: str,
    dataset: str,
    output_base: Path,
    tag: str,
) -> Path:
    spec = MODELS[alias]
    if dataset not in spec["datasets"]:
        raise ValueError(f"{alias} was not evaluated on {dataset} in the paper")

    template_root = root / "configs" / "aaai_public" / dataset
    target_root = root / "configs" / "generated" / tag / dataset / alias
    output_root = output_base / dataset / "models" / alias
    e1_dir = output_root / "e1_behavior_baseline"
    e4_dir = output_root / "e4_layer_direction_structure"

    e1 = read_yaml(template_root / "e1.yaml")
    e1["models"] = [model_row(alias, e1["models"][0])]
    e1["output_dir"] = str(e1_dir)
    e1["run"]["full_subset"] = True
    e1["run"]["debug_max_samples"] = None
    write_yaml(target_root / "e1.yaml", e1)

    e4 = read_yaml(template_root / "e4.yaml")
    e4["model"] = model_row(alias, e4["model"])
    e4["e1_behavior_path"] = str(e1_dir / alias / "behavior_normalized.jsonl")
    e4["e2b_output_dir"] = str(output_root / "unused_e2b")
    e4["e3_output_dir"] = str(output_root / "unused_e3")
    e4["output_dir"] = str(e4_dir)
    layers = set(spec["band"])
    if dataset == "sugarcrepe" and alias in HELDOUT and tag != "smoke":
        layers.update(HELDOUT[alias]["candidates"])
    e4["probe"]["layers"] = sorted(layers)
    e4["directional_metrics"]["enabled"] = False
    e4["conditions"]["random_negative_original"]["enabled"] = False
    e4["conditions"]["random_negative_swapped"]["enabled"] = False
    write_yaml(target_root / "e4.yaml", e4)

    if alias in HELDOUT and dataset == "sugarcrepe":
        split = HELDOUT[alias]
        e5 = read_yaml(root / "configs" / "s3e_e5_layer_direction_intervention.yaml")
        e5["subset_path"] = e1["subset_path"]
        e5["e1_behavior_path"] = str(e1_dir / alias / "behavior_normalized.jsonl")
        e5["e3_output_dir"] = str(output_root / "unused_e3")
        e5["e4_output_dir"] = str(e4_dir)
        e5["output_dir"] = str(
            output_root / "e5_heldout_direction_intervention" / alias
        )
        e5["model"] = model_row(alias, e5["model"])
        e5["samples"].update(
            {
                "primary_group": "strict_correct",
                "include_groups": ["strict_correct"],
                "max_samples_per_group": {
                    "strict_correct": split["evaluation_cap"]
                },
            }
        )
        for name, condition in e5["conditions"].items():
            condition["enabled"] = name in {
                "structured_stress_original",
                "structured_stress_swapped",
            }
            if "use_sidecar_if_missing" in condition:
                condition["use_sidecar_if_missing"] = False
        e5["controls"]["synthesize_missing_lexical"] = False
        e5["controls"]["synthesize_missing_random_negative"] = False
        e5["intervention"].update(
            {
                "direction_types": [
                    "stress_pc1",
                    "preserve_pc1",
                    "lexical_pc1",
                    "random",
                ],
                "primary_direction": "stress_pc1",
                "alpha_values": [0.0, 0.5, 1.0],
                "n_random_directions": 3,
                "batch_size": 2,
            }
        )
        e5["analysis"]["bootstrap_samples"] = 5000
        e5["reports"]["write_plots"] = False
        e5["reports"]["write_latex_tables"] = False
        e5["heldout_split"] = {
            "unit": "public_source_item",
            "split_unit": "image_id",
            "seed": 42,
            "discovery_fraction": split["discovery_fraction"],
            "evaluation_cap": split["evaluation_cap"],
            "layer_selection_discovery_cap": 512,
            "candidate_layers": split["candidates"],
            "direction_estimator": "paired_residual_mean_aware",
            "energy_matched_controls": True,
            "direction_estimation_partition": "discovery",
            "intervention_partition": "evaluation",
            "strict_pass_requires": [
                "stress_damage_ci_low_gt_0",
                "stress_minus_random_ci_low_gt_0",
                "stress_minus_preserve_ci_low_gt_0",
                "stress_minus_lexical_ci_low_gt_0",
                "noop_and_norm_safety",
            ],
        }
        e5["aaai_public"] = {
            "source": dataset,
            "model_alias": alias,
            "pooled_across_datasets": False,
            "layer_selection_source": "image_grouped_heldout_discovery",
            "intervention_design": (
                "image_grouped_heldout_paired_residual_lexical_centered_"
                "projection_energy_matched_v2"
            ),
        }
        write_yaml(target_root / "e5_heldout.yaml", e5)

    return target_root


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    parser.add_argument("--dataset", choices=["sugarcrepe", "winoground"], required=True)
    parser.add_argument("--output-base", type=Path)
    parser.add_argument("--tag", default="paper")
    args = parser.parse_args()
    root = args.root.resolve()
    output_base = (args.output_base or (root / "outputs" / args.tag)).resolve()
    target = configure(root, args.model, args.dataset, output_base, args.tag)
    print(target)


if __name__ == "__main__":
    main()
