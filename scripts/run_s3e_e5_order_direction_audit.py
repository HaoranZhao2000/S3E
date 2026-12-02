#!/usr/bin/env python3
"""Run the image-disjoint paired-residual intervention (paper Eqs. 4--5).

Discovery-only layer selection, held-out sampling, intervention conditions,
alpha values, and inference are delegated to the confirmatory held-out runner.
The wrapper can change the direction estimator, use an image-grouped split,
and add stress-energy-matched controls without touching confirmatory outputs.
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from e5_order_direction_estimators import (  # noqa: E402
    DIRECTION_ESTIMATORS,
    validate_direction_estimator,
)
import run_s3e_e5_heldout_direction_intervention as heldout  # noqa: E402


def isolated_output_dir(
    base_output_dir: Path,
    estimator: str,
    variant: str | None = None,
) -> Path:
    """Place audit results beside, never inside, the confirmatory E5 output."""

    estimator = validate_direction_estimator(estimator)
    base_output_dir = Path(base_output_dir)
    if base_output_dir.parent.name == "e5_heldout_direction_intervention":
        model_root = base_output_dir.parent.parent
        model_alias = base_output_dir.name
    else:
        model_root = base_output_dir.parent
        model_alias = base_output_dir.name
    leaf = estimator if variant is None else f"{estimator}_{variant}"
    return model_root / "e5_heldout_order_direction_audit" / model_alias / leaf


def parse_wrapper_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--direction-estimator",
        required=True,
        choices=DIRECTION_ESTIMATORS,
    )
    parser.add_argument(
        "--audit-output-dir",
        type=Path,
        help="Explicit isolated output directory (default: derived beside confirmatory E5).",
    )
    parser.add_argument(
        "--fixed-target-layer",
        type=int,
        help=(
            "Reuse a previously confirmed target layer instead of selecting a "
            "new layer for this audit. Required for matching_order and "
            "paired_residual_mean_aware unless --split-unit image_id selects "
            "the layer on the new grouped discovery partition."
        ),
    )
    parser.add_argument(
        "--split-unit",
        choices=("subset_id", "image_id"),
        default="subset_id",
        help="Hash this identifier for the discovery/evaluation split.",
    )
    parser.add_argument(
        "--energy-matched-controls",
        action="store_true",
        help=(
            "Also evaluate controls whose per-trial removed-vector norm is "
            "matched to the stress direction."
        ),
    )
    wrapper_args, forwarded = parser.parse_known_args()
    return wrapper_args, forwarded


def main() -> None:
    wrapper_args, forwarded = parse_wrapper_args()
    estimator = validate_direction_estimator(wrapper_args.direction_estimator)
    if (
        estimator in {"matching_order", "paired_residual_mean_aware"}
        and wrapper_args.fixed_target_layer is None
        and wrapper_args.split_unit != "image_id"
    ):
        raise ValueError(
            f"--fixed-target-layer is required for {estimator} unless a new "
            "image-grouped discovery split is selecting the layer internally"
        )
    config_path = Path(wrapper_args.config)
    original_read_config = heldout.base.read_config
    base_config = original_read_config(config_path)
    base_output = Path(base_config["output_dir"])
    audit_output = (
        wrapper_args.audit_output_dir
        if wrapper_args.audit_output_dir is not None
        else isolated_output_dir(
            base_output,
            estimator,
            (
                "_".join(
                    part
                    for part in (
                        wrapper_args.split_unit
                        if wrapper_args.split_unit != "subset_id"
                        else None,
                        "energy_matched"
                        if wrapper_args.energy_matched_controls
                        else None,
                    )
                    if part is not None
                )
                or None
            ),
        )
    )
    if audit_output.resolve() == base_output.resolve():
        raise ValueError(
            "Audit output must differ from the confirmatory held-out E5 output directory"
        )

    design = (
        (
            "image_grouped_heldout_paired_residual_lexical_centered_"
            "projection_energy_matched_v2"
            if wrapper_args.split_unit == "image_id"
            and wrapper_args.energy_matched_controls
            else "source_item_heldout_paired_residual_lexical_centered_projection_v1"
        )
        if estimator == "paired_residual_mean_aware"
        else f"source_item_heldout_e4_pc1_projection_{estimator}_v1"
    )

    def audit_read_config(_path: Path) -> dict[str, Any]:
        config = copy.deepcopy(base_config)
        config["output_dir"] = str(audit_output)
        config.setdefault("heldout_split", {})["direction_estimator"] = estimator
        config["heldout_split"]["split_unit"] = wrapper_args.split_unit
        config["heldout_split"][
            "energy_matched_controls"
        ] = wrapper_args.energy_matched_controls
        if wrapper_args.fixed_target_layer is not None:
            fixed_layer = int(wrapper_args.fixed_target_layer)
            candidates = [
                int(value)
                for value in config["heldout_split"].get("candidate_layers", [])
            ]
            if fixed_layer not in candidates:
                candidates.append(fixed_layer)
                config["heldout_split"]["candidate_layers"] = sorted(set(candidates))
            config["heldout_split"]["fixed_target_layer"] = fixed_layer
        config["heldout_split"]["intervention_design"] = design
        config["heldout_split"]["isolated_output_acknowledged"] = True
        config.setdefault("aaai_public", {})["intervention_design"] = design
        config["aaai_public"]["audit_only"] = True
        return config

    prior_argv = sys.argv
    heldout.base.read_config = audit_read_config
    sys.argv = [
        str(Path(__file__).resolve()),
        "--config",
        str(config_path),
        *forwarded,
    ]
    try:
        heldout.main()
    finally:
        sys.argv = prior_argv
        heldout.base.read_config = original_read_config

    print("\nOrder-aware E5 audit wrapper:")
    print(f"- direction_estimator: {estimator}")
    print(f"- fixed_target_layer: {wrapper_args.fixed_target_layer}")
    print(f"- split_unit: {wrapper_args.split_unit}")
    print(f"- energy_matched_controls: {wrapper_args.energy_matched_controls}")
    print(f"- confirmatory_output_untouched: {base_output}")
    print(f"- audit_output: {audit_output}")


if __name__ == "__main__":
    main()
