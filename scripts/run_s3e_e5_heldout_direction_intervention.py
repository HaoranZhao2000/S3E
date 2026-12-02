#!/usr/bin/env python3
"""Run discovery/evaluation-split E5 direction intervention with strict inference."""

from __future__ import annotations

import copy
import hashlib
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_s3e_e5_layer_direction_intervention as base  # noqa: E402
from e5_order_direction_estimators import (  # noqa: E402
    ORDER_NAMES,
    direction_estimation_matrix,
    matching_order_direction_matrix,
    paired_residual_mean_aware_bundle,
    validate_direction_estimator,
)
from run_s3e_e4_layer_direction_structure import layerwise_metrics, peak_layer_summary  # noqa: E402


DESIGN = "source_item_heldout_e4_pc1_projection_v1"


def split_value(group_id: str, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{group_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(2**64)


def split_records(
    records: list[dict[str, Any]],
    *,
    seed: int,
    discovery_fraction: float,
    group_key: str = "subset_id",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    discovery, evaluation = [], []
    for row in records:
        group_id = str(row.get(group_key, "")).strip()
        if not group_id:
            raise ValueError(
                f"Held-out split requires non-empty {group_key!r} for every record"
            )
        target = (
            discovery
            if split_value(group_id, seed) < discovery_fraction
            else evaluation
        )
        target.append(row)
    if not discovery or not evaluation:
        raise ValueError("Held-out split produced an empty partition")
    discovery_groups = {str(row[group_key]) for row in discovery}
    evaluation_groups = {str(row[group_key]) for row in evaluation}
    overlap = discovery_groups & evaluation_groups
    if overlap:
        raise AssertionError(
            f"Discovery/evaluation {group_key} leakage: "
            f"{len(overlap)} overlapping groups"
        )
    return discovery, evaluation


def bootstrap_mean(values: np.ndarray, *, samples: int, seed: int) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    boot = np.empty(samples, dtype=np.float64)
    for index in range(samples):
        draw = rng.integers(0, len(values), size=len(values))
        boot[index] = float(np.mean(values[draw]))
    return float(np.mean(values)), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def item_direction_values(rows: list[dict[str, Any]], alpha: float) -> dict[str, dict[str, float]]:
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        if float(row.get("alpha", -1)) != float(alpha):
            continue
        value = row.get("delta_expected_margin")
        if value is None:
            continue
        grouped[(str(row["direction_type"]), str(row["subset_id"]))].append(float(value))
    output: dict[str, dict[str, float]] = defaultdict(dict)
    for (direction, subset_id), values in grouped.items():
        output[direction][subset_id] = float(np.mean(values))
    return dict(output)


def heldout_inference(
    rows: list[dict[str, Any]],
    *,
    alpha: float,
    samples: int,
    seed: int,
    max_norm: float,
    design: str = DESIGN,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str, dict[str, Any]]:
    values = item_direction_values(rows, alpha)
    direction_rows = []
    for offset, direction in enumerate(("stress_pc1", "preserve_pc1", "lexical_pc1", "random")):
        item_values = np.asarray(list(values.get(direction, {}).values()), dtype=np.float64)
        mean_delta, ci_low, ci_high = bootstrap_mean(item_values, samples=samples, seed=seed + offset)
        direction_rows.append(
            {
                "intervention_design": design,
                "alpha": alpha,
                "direction_type": direction,
                "n_source_items": len(item_values),
                "mean_signed_margin_change": mean_delta,
                "ci_low_95_signed_margin_change": ci_low,
                "ci_high_95_signed_margin_change": ci_high,
                "mean_margin_damage": -mean_delta,
                "ci_low_95_margin_damage": -ci_high,
                "ci_high_95_margin_damage": -ci_low,
            }
        )

    stress = values.get("stress_pc1", {})
    contrast_rows = []
    point_pass = True
    ci_pass = True
    for offset, control in enumerate(("random", "preserve_pc1", "lexical_pc1"), start=20):
        control_values = values.get(control, {})
        common = sorted(set(stress) & set(control_values))
        damage_excess = np.asarray(
            [(-stress[item]) - (-control_values[item]) for item in common], dtype=np.float64
        )
        mean_excess, ci_low, ci_high = bootstrap_mean(
            damage_excess, samples=samples, seed=seed + offset
        )
        point_pass = point_pass and mean_excess > 0
        ci_pass = ci_pass and ci_low > 0
        contrast_rows.append(
            {
                "intervention_design": design,
                "alpha": alpha,
                "control_direction": control,
                "n_source_items": len(common),
                "stress_minus_control_margin_damage": mean_excess,
                "ci_low_95": ci_low,
                "ci_high_95": ci_high,
                "pct_items_stress_more_damaging": (
                    float(np.mean(damage_excess > 0)) if len(damage_excess) else None
                ),
            }
        )

    stress_values = np.asarray(list(stress.values()), dtype=np.float64)
    _, stress_delta_low, stress_delta_high = bootstrap_mean(
        stress_values, samples=samples, seed=seed + 99
    )
    stress_damage_ci_low = -stress_delta_high
    noop_rows = [row for row in rows if float(row.get("alpha", -1)) == 0.0]
    noop_margin_max = max(
        (abs(float(row.get("delta_expected_margin") or 0.0)) for row in noop_rows), default=0.0
    )
    noop_flip_rate = (
        float(np.mean([bool(row.get("changed_choice")) for row in noop_rows])) if noop_rows else 0.0
    )
    max_abs_norm_change = max(
        (
            abs(float(row["relative_norm_change"]))
            for row in rows
            if row.get("relative_norm_change") is not None
        ),
        default=0.0,
    )
    safety_pass = noop_margin_max <= 1e-5 and noop_flip_rate == 0.0 and max_abs_norm_change <= max_norm
    point_pass = point_pass and float(np.mean(-stress_values)) > 0 if len(stress_values) else False
    ci_pass = ci_pass and stress_damage_ci_low > 0
    status = "PASS" if safety_pass and ci_pass else "INCONCLUSIVE" if safety_pass and point_pass else "FAIL"
    audit = {
        "noop_margin_change_abs_max": noop_margin_max,
        "noop_choice_flip_rate": noop_flip_rate,
        "max_abs_relative_norm_change": max_abs_norm_change,
        "safety_pass": safety_pass,
        "point_criteria_pass": point_pass,
        "ci_criteria_pass": ci_pass,
    }
    return direction_rows, contrast_rows, status, audit


def write_heldout_report(
    path: Path,
    *,
    config: dict[str, Any],
    split_counts: dict[str, int],
    selected_layer: int,
    peak: dict[str, Any],
    direction_rows: list[dict[str, Any]],
    contrast_rows: list[dict[str, Any]],
    audit: dict[str, Any],
    status: str,
    design: str = DESIGN,
    order_decisions: dict[str, Any] | None = None,
) -> None:
    lines = [
        "# Held-out E5 Direction Intervention",
        "",
        f"- design: `{design}`",
        f"- direction estimator: `{config.get('heldout_split', {}).get('direction_estimator', 'pooled_current')}`",
        f"- source: `{config.get('aaai_public', {}).get('source')}`",
        f"- split unit: `{config.get('heldout_split', {}).get('split_unit', 'subset_id')}`",
        f"- energy-matched controls: `{config.get('heldout_split', {}).get('energy_matched_controls', False)}`",
        f"- discovery source items: `{split_counts['discovery']}`",
        f"- evaluation source items available: `{split_counts['evaluation']}`",
        f"- evaluation source items run: `{split_counts.get('evaluation_run', 'unknown')}`",
        f"- discovery images: `{split_counts.get('discovery_images', 'unknown')}`",
        f"- evaluation images: `{split_counts.get('evaluation_images', 'unknown')}`",
        f"- overlapping images: `{split_counts.get('overlap_images', 'unknown')}`",
        f"- selected layer from discovery candidates: `{selected_layer}`",
        f"- selection mode: `{config.get('heldout_split', {}).get('selection_mode', 'discovery_peak_combined')}`",
        f"- discovery peak summary: `{peak}`",
        "",
        "## Signed direction effects",
        "",
    ]
    for row in direction_rows:
        lines.append(
            f"- {row['direction_type']}: damage={row['mean_margin_damage']}, "
            f"95% CI=[{row['ci_low_95_margin_damage']}, {row['ci_high_95_margin_damage']}]"
        )
    lines.extend(["", "## Stress-specific damage contrasts", ""])
    for row in contrast_rows:
        lines.append(
            f"- vs {row['control_direction']}: excess={row['stress_minus_control_margin_damage']}, "
            f"95% CI=[{row['ci_low_95']}, {row['ci_high_95']}]"
        )
    lines.extend(["", "## Safety", "", *(f"- {key}: `{value}`" for key, value in audit.items())])
    lines.extend(["", "## Strict decision", "", f"`{status}`", ""])
    if order_decisions:
        lines.extend(["## Matching-order decisions", ""])
        for order, payload in order_decisions.items():
            lines.append(f"- {order}: `{payload['status']}`")
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def add_energy_matched_control_directions(
    direction_rows: list[dict[str, Any]],
    direction_map: dict[str, np.ndarray],
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Duplicate controls with per-trial removal energy matched to stress."""

    output_rows = list(direction_rows)
    output_map = dict(direction_map)
    stress_by_layer_order = {
        (int(row["layer"]), row.get("matching_order")): row
        for row in direction_rows
        if row.get("direction_type") == "stress_pc1"
    }
    controls = {"preserve_pc1", "lexical_pc1", "random"}
    for row in direction_rows:
        direction_type = str(row.get("direction_type"))
        if direction_type not in controls:
            continue
        key = (int(row["layer"]), row.get("matching_order"))
        stress_row = stress_by_layer_order.get(key)
        if stress_row is None:
            raise ValueError(
                "Energy-matched control has no stress reference for "
                f"layer/order={key}"
            )
        direction_id = f"{row['direction_id']}_energy_matched_to_stress"
        if direction_id in output_map:
            raise ValueError(f"Duplicate energy-matched direction: {direction_id}")
        cloned = {
            **row,
            "direction_id": direction_id,
            "direction_type": f"{direction_type}_energy_matched",
            "intervention_mode": "stress_energy_matched_projection",
            "energy_match_reference_direction_id": stress_row["direction_id"],
            "energy_match_reference_projection_offset": float(
                stress_row.get("projection_offset", 0.0)
            ),
            "source_of_direction": (
                f"{row.get('source_of_direction', 'control_direction')}"
                "_stress_energy_matched"
            ),
        }
        output_rows.append(cloned)
        output_map[direction_id] = output_map[str(row["direction_id"])]
    return output_rows, output_map


def main() -> None:
    args = base.parse_args()
    config_path = Path(args.config)
    config = base.read_config(config_path)
    split_cfg = config.get("heldout_split") or {}
    direction_estimator = validate_direction_estimator(
        split_cfg.get("direction_estimator", "pooled_current")
    )
    if (
        direction_estimator != "pooled_current"
        and Path(config["output_dir"]).name != direction_estimator
        and not bool(split_cfg.get("isolated_output_acknowledged", False))
    ):
        raise ValueError(
            "A non-pooled direction audit may not reuse the confirmatory output "
            "directory. Use run_s3e_e5_order_direction_audit.py or set an "
            "isolated output_dir and heldout_split.isolated_output_acknowledged=true."
        )
    intervention_design = str(
        split_cfg.get(
            "intervention_design",
            DESIGN
            if direction_estimator == "pooled_current"
            else f"source_item_heldout_e4_pc1_projection_{direction_estimator}_v1",
        )
    )
    seed = int(split_cfg.get("seed", config.get("seed", 42)))
    discovery_fraction = float(split_cfg.get("discovery_fraction", 0.8))
    split_unit = str(split_cfg.get("split_unit", "subset_id"))
    if split_unit not in {"subset_id", "image_id"}:
        raise ValueError(
            "heldout_split.split_unit must be 'subset_id' or 'image_id'"
        )
    energy_matched_controls = bool(
        split_cfg.get("energy_matched_controls", False)
    )
    layer_selection_cap = int(split_cfg.get("layer_selection_discovery_cap", 512))
    if args.debug_max_samples:
        layer_selection_cap = min(layer_selection_cap, 64)
    candidate_layers = [int(value) for value in split_cfg.get("candidate_layers", [])]
    if not candidate_layers:
        raise ValueError("heldout_split.candidate_layers is required")

    subset = base.attach_resolved_image_paths(base.load_jsonl(Path(config["subset_path"])), config)
    behavior = base.load_jsonl(Path(config["e1_behavior_path"]))
    base.validate_subset_behavior_alignment(subset, behavior, True)
    labels = base.create_behavior_pair_labels(behavior)
    label_map = {str(row["subset_id"]): row for row in labels}
    strict_records = [
        {**row, **label_map[str(row["subset_id"])]}
        for row in subset
        if str(row.get("subset_id")) in label_map
        and label_map[str(row["subset_id"])].get("behavior_group") == "strict_correct"
    ]
    discovery_records, evaluation_records = split_records(
        strict_records,
        seed=seed,
        discovery_fraction=discovery_fraction,
        group_key=split_unit,
    )
    discovery_ids = {str(row["subset_id"]) for row in discovery_records}
    evaluation_ids = {str(row["subset_id"]) for row in evaluation_records}
    if discovery_ids & evaluation_ids:
        raise AssertionError("Discovery/evaluation source-item leakage")
    discovery_images = {
        str(row.get("image_id", "")).strip() for row in discovery_records
    } - {""}
    evaluation_images = {
        str(row.get("image_id", "")).strip() for row in evaluation_records
    } - {""}
    image_overlap = discovery_images & evaluation_images
    if split_unit == "image_id" and image_overlap:
        raise AssertionError(
            f"Grouped held-out split has {len(image_overlap)} overlapping images"
        )

    layer_records = discovery_records
    if len(layer_records) > layer_selection_cap:
        layer_records = base.deterministic_stratified_sample(
            layer_records, layer_selection_cap, seed, ("stress_type",)
        )
    layer_ids = {str(row["subset_id"]) for row in layer_records}
    vectors, metadata = base.load_e4_vectors(config)
    layer_metadata = [
        row
        for row in metadata
        if str(row.get("subset_id")) in layer_ids and int(row.get("layer_id", -1)) in candidate_layers
    ]
    layer_rows = layerwise_metrics(
        vectors, layer_metadata, layer_records, "behavior_group", "behavior_group"
    )
    peak_rows = peak_layer_summary(layer_rows, "strict_correct")
    peak = peak_rows[0] if peak_rows else {}
    fixed_target_layer = split_cfg.get("fixed_target_layer")
    selected_layer = (
        int(fixed_target_layer)
        if fixed_target_layer is not None
        else int(peak.get("peak_combined_layer"))
    )
    if fixed_target_layer is not None and selected_layer not in candidate_layers:
        raise ValueError(
            f"heldout_split.fixed_target_layer={selected_layer} must be present "
            f"in candidate_layers={candidate_layers}"
        )

    runtime_config = copy.deepcopy(config)
    runtime_config["intervention"]["primary_target_layer"] = selected_layer
    runtime_config["intervention"]["secondary_target_layers"] = []
    runtime_config["intervention"]["control_layers"] = []
    runtime_config.setdefault("heldout_split", {})["selected_layer"] = selected_layer
    runtime_config["heldout_split"]["selection_mode"] = (
        "fixed_confirmatory_layer"
        if fixed_target_layer is not None
        else "discovery_peak_combined"
    )
    runtime_config["heldout_split"]["intervention_design"] = intervention_design
    runtime_config["heldout_split"]["direction_estimator"] = direction_estimator
    runtime_config["heldout_split"]["split_unit"] = split_unit
    runtime_config["heldout_split"][
        "energy_matched_controls"
    ] = energy_matched_controls
    runtime_config["heldout_split"]["effective_layer_selection_discovery_cap"] = layer_selection_cap
    args.target_layer = selected_layer
    args.target_layers = None
    original_read_config = base.read_config

    def heldout_choose(
        records: list[dict[str, Any]],
        behavior_labels: list[dict[str, Any]],
        cfg: dict[str, Any],
        parsed_args: Any,
    ) -> list[dict[str, Any]]:
        mapping = {str(row["subset_id"]): row for row in behavior_labels}
        rows = [
            {**row, **mapping[str(row["subset_id"])]}
            for row in records
            if str(row.get("subset_id")) in evaluation_ids
            and str(row.get("subset_id")) in mapping
            and mapping[str(row["subset_id"])].get("behavior_group") == "strict_correct"
        ]
        cap = int((cfg.get("samples") or {}).get("max_samples_per_group", {}).get("strict_correct", 500))
        if len(rows) > cap:
            rows = base.deterministic_stratified_sample(rows, cap, seed, ("stress_type",))
        if parsed_args.debug_max_samples and len(rows) > int(parsed_args.debug_max_samples):
            rows = base.deterministic_stratified_sample(
                rows, int(parsed_args.debug_max_samples), seed, ("stress_type",)
            )
        return sorted(rows, key=lambda row: str(row["subset_id"]))

    def discovery_directions(
        cfg: dict[str, Any], layers: list[int], cfg_hash: str, parsed_args: Any = None
    ) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
        rng = np.random.default_rng(seed)
        direction_types = set(base.resolve_direction_types(cfg, parsed_args))
        n_random = base.resolve_random_direction_count(cfg, parsed_args)
        group_map = {
            "stress_pc1": "structured_stress",
            "preserve_pc1": "preserve",
            "lexical_pc1": "lexical",
        }
        rows, directions = [], {}
        for layer in layers:
            reference_dim = None
            reference_dim_by_order: dict[str, int] = {}
            paired_centers: dict[str, np.ndarray] | None = None
            if direction_estimator == "paired_residual_mean_aware":
                (
                    paired_directions,
                    paired_offsets,
                    paired_centers,
                    estimator_audit,
                ) = paired_residual_mean_aware_bundle(
                    vectors,
                    metadata,
                    discovery_ids,
                    layer,
                )
                for direction_type in group_map:
                    if direction_type not in direction_types:
                        continue
                    direction = base.normalize_direction(
                        paired_directions[direction_type]
                    )
                    reference_dim = len(direction)
                    for order in ORDER_NAMES:
                        reference_dim_by_order[order] = len(direction)
                        direction_id = (
                            f"layer{layer}_{direction_type}_{order}"
                        )
                        directions[direction_id] = direction
                        rows.append(
                            {
                                "direction_id": direction_id,
                                "direction_type": direction_type,
                                "matching_order": order,
                                "layer": layer,
                                "vector_dim": len(direction),
                                "norm": float(np.linalg.norm(direction)),
                                "source_of_direction": (
                                    "heldout_discovery_paired_residual_vectors"
                                ),
                                "direction_definition": (
                                    estimator_audit[
                                        "primary_definition"
                                        if direction_type == "stress_pc1"
                                        else (
                                            "preserve_control_definition"
                                            if direction_type == "preserve_pc1"
                                            else "lexical_control_definition"
                                        )
                                    ]
                                ),
                                "projection_offset": paired_offsets[
                                    direction_type
                                ][order],
                                "projection_center": (
                                    f"discovery_lexical_centroid_{order}"
                                ),
                                "split_role": "discovery",
                                **estimator_audit,
                                "config_hash": cfg_hash,
                            }
                        )
            else:
                for direction_type, group in group_map.items():
                    if direction_type not in direction_types:
                        continue
                    orders = (
                        ORDER_NAMES
                        if direction_estimator == "matching_order"
                        else (None,)
                    )
                    for order in orders:
                        if order is None:
                            matrix, estimator_audit = direction_estimation_matrix(
                                vectors,
                                metadata,
                                discovery_ids,
                                group,
                                layer,
                                direction_estimator,
                            )
                        else:
                            matrix, estimator_audit = matching_order_direction_matrix(
                                vectors,
                                metadata,
                                discovery_ids,
                                group,
                                layer,
                                order,
                            )
                        direction = base.pc1_direction(matrix)
                        if direction is None:
                            raise ValueError(
                                f"No discovery direction for {direction_type} at "
                                f"layer {layer}, order={order}"
                            )
                        direction = base.normalize_direction(direction)
                        reference_dim = len(direction)
                        if order is not None:
                            reference_dim_by_order[order] = len(direction)
                        order_suffix = "" if order is None else f"_{order}"
                        direction_id = f"layer{layer}_{direction_type}{order_suffix}"
                        directions[direction_id] = direction
                        rows.append(
                            {
                                "direction_id": direction_id,
                                "direction_type": direction_type,
                                "matching_order": order,
                                "layer": layer,
                                "vector_dim": len(direction),
                                "norm": float(np.linalg.norm(direction)),
                                "source_of_direction": "heldout_discovery_e4_vectors",
                                "split_role": "discovery",
                                **estimator_audit,
                                "config_hash": cfg_hash,
                            }
                        )
            if "random" in direction_types:
                if reference_dim is None:
                    raise ValueError(f"Cannot resolve random direction dimension at layer {layer}")
                random_units: list[tuple[int, str | None, np.ndarray]] = []
                if direction_estimator == "matching_order":
                    # Preserve the original matching-order audit: independent
                    # norm-matched random axes are drawn for each order.
                    for order in ORDER_NAMES:
                        for index in range(n_random):
                            random_units.append(
                                (
                                    index,
                                    order,
                                    base.normalize_direction(
                                        rng.normal(size=reference_dim).astype(
                                            np.float32
                                        )
                                    ),
                                )
                            )
                elif direction_estimator == "paired_residual_mean_aware":
                    # The paired-residual axis is shared across orders, so each
                    # random control axis is also shared; only its lexical
                    # centroid offset is order specific.
                    for index in range(n_random):
                        direction = base.normalize_direction(
                            rng.normal(size=reference_dim).astype(np.float32)
                        )
                        for order in ORDER_NAMES:
                            random_units.append((index, order, direction))
                else:
                    for index in range(n_random):
                        random_units.append(
                            (
                                index,
                                None,
                                base.normalize_direction(
                                    rng.normal(size=reference_dim).astype(
                                        np.float32
                                    )
                                ),
                            )
                        )
                for index, order, direction in random_units:
                    order_dim = len(direction)
                    if (
                        order is not None
                        and reference_dim_by_order.get(order) != order_dim
                    ):
                        raise ValueError(
                            "Random direction dimension does not match "
                            f"order={order}"
                        )
                    projection_offset = 0.0
                    projection_center = "origin"
                    if paired_centers is not None and order is not None:
                        projection_offset = float(
                            np.dot(paired_centers[order], direction)
                        )
                        projection_center = (
                            f"discovery_lexical_centroid_{order}"
                        )
                    order_suffix = "" if order is None else f"_{order}"
                    direction_id = (
                        f"layer{layer}_random_{index:02d}{order_suffix}"
                    )
                    directions[direction_id] = direction
                    rows.append(
                        {
                            "direction_id": direction_id,
                            "direction_type": "random",
                            "matching_order": order,
                            "layer": layer,
                            "vector_dim": order_dim,
                            "norm": float(np.linalg.norm(direction)),
                            "source_of_direction": f"heldout_random_seed_{seed}",
                            "projection_offset": projection_offset,
                            "projection_center": projection_center,
                            "split_role": "control",
                            "config_hash": cfg_hash,
                        }
                    )
        if energy_matched_controls:
            rows, directions = add_energy_matched_control_directions(
                rows, directions
            )
        return rows, directions

    base.parse_args = lambda: args
    base.read_config = lambda _path: copy.deepcopy(runtime_config)
    base.choose_records = heldout_choose
    base.build_pc1_directions = discovery_directions
    base.determine_status = lambda *_args, **_kwargs: "PENDING_HELDOUT_BOOTSTRAP"
    try:
        base.main()
    finally:
        base.read_config = original_read_config

    if args.dry_run:
        return
    output_dir = Path(runtime_config["output_dir"])
    raw_rows = base.load_jsonl(output_dir / "intervention_raw.jsonl")
    alpha = max(float(value) for value in base.resolve_alpha_values(runtime_config, args))
    bootstrap_samples = int((runtime_config.get("analysis") or {}).get("bootstrap_samples", 1000))
    max_norm = float((runtime_config.get("warnings") or {}).get("max_mean_relative_norm_change", 0.30))
    direction_stats, contrasts, status, audit = heldout_inference(
        raw_rows,
        alpha=alpha,
        samples=bootstrap_samples,
        seed=seed,
        max_norm=max_norm,
        design=intervention_design,
    )
    order_direction_stats: list[dict[str, Any]] = []
    order_contrasts: list[dict[str, Any]] = []
    order_decisions: dict[str, Any] = {}
    order_specific_estimator = direction_estimator in {
        "matching_order",
        "paired_residual_mean_aware",
    }
    if order_specific_estimator:
        for order_index, order in enumerate(ORDER_NAMES):
            order_rows = [
                row
                for row in raw_rows
                if str(row.get("condition_name", "")).endswith(f"_{order}")
                and str(row.get("direction_order")) == order
            ]
            order_effects, order_control_contrasts, order_status, order_audit = (
                heldout_inference(
                    order_rows,
                    alpha=alpha,
                    samples=bootstrap_samples,
                    seed=seed + 1000 * (order_index + 1),
                    max_norm=max_norm,
                    design=f"{intervention_design}_{order}",
                )
            )
            for row in order_effects:
                row["evaluation_order"] = order
            for row in order_control_contrasts:
                row["evaluation_order"] = order
            order_direction_stats.extend(order_effects)
            order_contrasts.extend(order_control_contrasts)
            order_decisions[order] = {
                "status": order_status,
                "audit": order_audit,
                "raw_rows": len(order_rows),
            }
    base.write_csv(output_dir / "heldout_signed_direction_effects.csv", direction_stats)
    base.write_csv(output_dir / "heldout_signed_contrasts.csv", contrasts)
    if order_specific_estimator:
        base.write_csv(
            output_dir / "heldout_signed_direction_effects_by_order.csv",
            order_direction_stats,
        )
        base.write_csv(
            output_dir / "heldout_signed_contrasts_by_order.csv",
            order_contrasts,
        )
        base.write_json(
            output_dir / "heldout_order_decisions.json",
            order_decisions,
        )
    base.write_csv(output_dir / "discovery_layerwise_metrics.csv", layer_rows)
    base.write_csv(output_dir / "discovery_peak_layer_summary.csv", peak_rows)
    selected_eval_ids = {str(row["subset_id"]) for row in raw_rows}
    manifest = [
        {
            "subset_id": row["subset_id"],
            "source": row.get("source"),
            "stress_type": row.get("stress_type"),
            "image_id": row.get("image_id"),
            "split": "discovery" if str(row["subset_id"]) in discovery_ids else "evaluation",
            "used_for_direction_estimation": str(row["subset_id"]) in discovery_ids,
            "used_for_intervention_evaluation": str(row["subset_id"]) in selected_eval_ids,
        }
        for row in strict_records
    ]
    base.write_csv(output_dir / "heldout_split_manifest.csv", manifest)
    split_counts = {
        "discovery": len(discovery_ids),
        "evaluation": len(evaluation_ids),
        "evaluation_run": len(selected_eval_ids),
        "discovery_images": len(discovery_images),
        "evaluation_images": len(evaluation_images),
        "overlap_images": len(image_overlap),
    }
    base.write_json(
        output_dir / "heldout_strict_decision.json",
        {
            "design": intervention_design,
            "direction_estimator": direction_estimator,
            "status": status,
            "selected_layer": selected_layer,
            "selection_mode": runtime_config["heldout_split"]["selection_mode"],
            "split_unit": split_unit,
            "energy_matched_controls": energy_matched_controls,
            "split_counts": split_counts,
            "audit": audit,
            "order_decisions": order_decisions,
        },
    )
    write_heldout_report(
        output_dir / "heldout_direction_intervention_report.md",
        config=runtime_config,
        split_counts=split_counts,
        selected_layer=selected_layer,
        peak=peak,
        direction_rows=direction_stats,
        contrast_rows=contrasts,
        audit=audit,
        status=status,
        design=intervention_design,
        order_decisions=order_decisions,
    )
    print("\nHeld-out strict inference:")
    print(f"- discovery_items: {len(discovery_ids)}")
    print(f"- evaluation_items_available: {len(evaluation_ids)}")
    print(f"- split_unit: {split_unit}")
    print(f"- discovery_images: {len(discovery_images)}")
    print(f"- evaluation_images: {len(evaluation_images)}")
    print(f"- overlapping_images: {len(image_overlap)}")
    print(f"- energy_matched_controls: {energy_matched_controls}")
    print(f"- selected_layer: {selected_layer}")
    print(f"- selection_mode: {runtime_config['heldout_split']['selection_mode']}")
    print(f"- direction_estimator: {direction_estimator}")
    print(f"- strict_status: {status}")
    if order_decisions:
        print(
            "- order_statuses: "
            + ", ".join(
                f"{order}={payload['status']}"
                for order, payload in order_decisions.items()
            )
        )
    print("- note: heldout strict_status supersedes the provisional base-run status above")
    print(f"- report: {output_dir / 'heldout_direction_intervention_report.md'}")


if __name__ == "__main__":
    main()
