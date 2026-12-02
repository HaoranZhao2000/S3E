#!/usr/bin/env python3
"""Generate an isolated E4 config for one AAAI public-control extension."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import yaml


MODES = ("same_image_human", "shuffled_image", "blank_image")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--subset-path", type=Path, required=True)
    parser.add_argument("--model-alias", default="qwen3vl_8b")
    parser.add_argument("--fixed-layer-band", default="18-35")
    parser.add_argument("--base-config", type=Path)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()

    base_path = args.base_config or (
        args.repo_root
        / "configs"
        / "aaai_public_models"
        / "sugarcrepe"
        / args.model_alias
        / "e4.yaml"
    )
    if not base_path.exists():
        raise FileNotFoundError(f"Missing base E4 config: {base_path}")
    config = copy.deepcopy(yaml.safe_load(base_path.read_text(encoding="utf-8")))
    configured_alias = str((config.get("model") or {}).get("model_alias") or "")
    if configured_alias != args.model_alias:
        raise ValueError(
            f"Base config model alias is {configured_alias!r}, expected {args.model_alias!r}"
        )
    output_dir = args.output_root or (
        args.bundle_root
        / "outputs"
        / "extensions"
        / "sugarcrepe"
        / args.model_alias
        / args.mode
        / "e4_layer_direction_structure"
    )
    config["subset_path"] = str(args.subset_path.resolve())
    config["output_dir"] = str(output_dir.resolve())
    config["overwrite"] = False
    config["conditions"]["random_negative_original"]["enabled"] = False
    config["conditions"]["random_negative_swapped"]["enabled"] = False
    config["directional_metrics"]["enabled"] = False
    config["analysis"]["behavior_groups"] = ["strict_correct"]
    config["analysis"]["run_directional_correct_only"] = False
    config["reports"]["write_plots"] = False
    config["reports"]["write_latex_tables"] = False
    config["aaai_extension"] = {
        "mode": args.mode,
        "source": "sugarcrepe",
        "model_alias": args.model_alias,
        "sample_selection": "existing_e1_strict_correct_only",
        "fixed_layer_band": args.fixed_layer_band,
        "lexical_slot_semantics": (
            "same_image_human_positive"
            if args.mode == "same_image_human"
            else "legacy_lexical_control"
        ),
        "definition_warning": (
            "For same_image_human, E4 condition names retain the lexical slot for "
            "pipeline compatibility, but the caption is a distinct same-image "
            "human positive and must not be reported as lexical."
        ),
    }

    target_path = (
        args.repo_root
        / "configs"
        / "aaai_extensions"
        / "sugarcrepe"
        / args.model_alias
        / args.mode
        / "e4.yaml"
    )
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print(f"Generated extension config: {target_path}")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()
