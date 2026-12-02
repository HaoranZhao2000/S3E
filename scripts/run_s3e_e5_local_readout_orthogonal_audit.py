#!/usr/bin/env python3
"""Run held-out E5 after local A/B-readout residualization (paper Eq. 6).

The audit uses the same image-disjoint split and paired-residual stress
definition as the confirmatory E5 analysis.  It compares the original stress
axis, its residual outside the joint original/swapped local-readout span, the
local-readout axes themselves, and controls whose per-trial removal energy is
matched to the orthogonalized stress intervention.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(SCRIPT_DIR))

import run_s3e_e5_layer_direction_intervention as base  # noqa: E402
from e5_order_direction_estimators import (  # noqa: E402
    ORDER_NAMES,
    paired_residual_mean_aware_bundle,
)


def split_value(group_id: str, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{group_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(2**64)


def split_records(
    records: list[dict[str, Any]],
    *,
    seed: int,
    discovery_fraction: float,
    group_key: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    discovery, evaluation = [], []
    for row in records:
        group_id = str(row.get(group_key, "")).strip()
        if not group_id:
            raise ValueError(f"Missing split key {group_key!r}")
        target = (
            discovery
            if split_value(group_id, seed) < discovery_fraction
            else evaluation
        )
        target.append(row)
    discovery_groups = {str(row[group_key]) for row in discovery}
    evaluation_groups = {str(row[group_key]) for row in evaluation}
    if discovery_groups & evaluation_groups:
        raise AssertionError(f"{group_key} leakage across discovery/evaluation")
    return discovery, evaluation


def normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError("Cannot normalize a zero or non-finite vector")
    return vector / norm


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def cluster_bootstrap_mean(
    values: dict[str, float],
    item_to_cluster: dict[str, str],
    *,
    iterations: int,
    seed: int,
) -> tuple[float, float, float, int]:
    common = sorted(set(values) & set(item_to_cluster))
    if not common:
        return math.nan, math.nan, math.nan, 0
    by_cluster: dict[str, list[str]] = defaultdict(list)
    for item in common:
        by_cluster[item_to_cluster[item]].append(item)
    clusters = sorted(by_cluster)
    estimate = float(np.mean([values[item] for item in common]))
    rng = np.random.default_rng(seed)
    means = np.empty(iterations, dtype=np.float64)
    for index in range(iterations):
        sampled = rng.choice(clusters, size=len(clusters), replace=True)
        draw = [
            values[item]
            for cluster in sampled
            for item in by_cluster[str(cluster)]
        ]
        means[index] = float(np.mean(draw))
    low, high = np.quantile(means, (0.025, 0.975))
    return estimate, float(low), float(high), len(clusters)


def paired_cluster_contrast(
    left: dict[str, float],
    right: dict[str, float],
    item_to_cluster: dict[str, str],
    *,
    iterations: int,
    seed: int,
) -> tuple[float, float, float, int, int]:
    common = sorted(set(left) & set(right) & set(item_to_cluster))
    difference = {item: left[item] - right[item] for item in common}
    estimate, low, high, clusters = cluster_bootstrap_mean(
        difference,
        item_to_cluster,
        iterations=iterations,
        seed=seed,
    )
    return estimate, low, high, len(common), clusters


def item_damage(
    raw_rows: Sequence[dict[str, Any]], *, alpha: float
) -> dict[str, dict[str, dict[str, float]]]:
    grouped: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for row in raw_rows:
        if float(row.get("alpha", -1)) != alpha:
            continue
        condition = str(row.get("condition_name", ""))
        if condition not in {
            "structured_stress_original",
            "structured_stress_swapped",
        }:
            continue
        order = "original" if condition.endswith("_original") else "swapped"
        delta = row.get("delta_expected_margin")
        if delta is None:
            continue
        grouped[
            (
                str(row.get("direction_type")),
                order,
                str(row["subset_id"]),
            )
        ].append(-float(delta))
    output: dict[str, dict[str, dict[str, float]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for (direction, order, subset_id), values in grouped.items():
        output[direction][order][subset_id] = float(np.mean(values))
    for direction, by_order in list(output.items()):
        common = sorted(
            set(by_order.get("original", {})) & set(by_order.get("swapped", {}))
        )
        output[direction]["overall"] = {
            subset_id: 0.5
            * (
                by_order["original"][subset_id]
                + by_order["swapped"][subset_id]
            )
            for subset_id in common
        }
    return {
        direction: {order: dict(values) for order, values in by_order.items()}
        for direction, by_order in output.items()
    }


def analyze(
    *,
    raw_rows: list[dict[str, Any]],
    axes_manifest: dict[str, Any],
    output_dir: Path,
    bootstrap_iterations: int,
    seed: int,
) -> None:
    alpha = max(float(row["alpha"]) for row in raw_rows)
    damages = item_damage(raw_rows, alpha=alpha)
    item_to_cluster: dict[str, str] = {}
    for row in raw_rows:
        subset_id = str(row["subset_id"])
        image_id = str(row.get("image_id") or "")
        if image_id:
            prior = item_to_cluster.setdefault(subset_id, image_id)
            if prior != image_id:
                raise ValueError(f"Item {subset_id} maps to multiple image clusters")

    directions = (
        "stress_pc1",
        "stress_orthogonal_local_readout",
        "local_readout_gradient",
        "preserve_pc1_energy_matched",
        "lexical_pc1_energy_matched",
        "random_energy_matched",
    )
    effect_rows: list[dict[str, Any]] = []
    for direction_index, direction in enumerate(directions):
        for order_index, order in enumerate(("overall", "original", "swapped")):
            values = damages.get(direction, {}).get(order, {})
            estimate, low, high, clusters = cluster_bootstrap_mean(
                values,
                item_to_cluster,
                iterations=bootstrap_iterations,
                seed=seed + direction_index * 100 + order_index,
            )
            effect_rows.append(
                {
                    "direction_type": direction,
                    "order": order,
                    "alpha": alpha,
                    "n_items": len(values),
                    "n_image_clusters": clusters,
                    "mean_margin_damage": estimate,
                    "ci_low_95_cluster": low,
                    "ci_high_95_cluster": high,
                    "fraction_items_damage_gt_zero": (
                        float(np.mean(np.asarray(list(values.values())) > 0))
                        if values
                        else math.nan
                    ),
                }
            )

    contrast_controls = (
        "stress_pc1",
        "local_readout_gradient",
        "preserve_pc1_energy_matched",
        "lexical_pc1_energy_matched",
        "random_energy_matched",
    )
    contrast_rows: list[dict[str, Any]] = []
    target = "stress_orthogonal_local_readout"
    for control_index, control in enumerate(contrast_controls):
        for order_index, order in enumerate(("overall", "original", "swapped")):
            estimate, low, high, n_items, clusters = paired_cluster_contrast(
                damages.get(target, {}).get(order, {}),
                damages.get(control, {}).get(order, {}),
                item_to_cluster,
                iterations=bootstrap_iterations,
                seed=seed + 1000 + control_index * 100 + order_index,
            )
            contrast_rows.append(
                {
                    "left_direction": target,
                    "right_direction": control,
                    "contrast": f"{target}_minus_{control}",
                    "order": order,
                    "alpha": alpha,
                    "n_items": n_items,
                    "n_image_clusters": clusters,
                    "mean_damage_difference": estimate,
                    "ci_low_95_cluster": low,
                    "ci_high_95_cluster": high,
                }
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "local_readout_orthogonal_effects.csv", effect_rows)
    write_csv(output_dir / "local_readout_orthogonal_contrasts.csv", contrast_rows)
    audit = {
        "audit_name": "heldout_local_readout_orthogonal_e5_v1",
        "alpha": alpha,
        "bootstrap_iterations": bootstrap_iterations,
        "seed": seed,
        "n_source_items": len(item_to_cluster),
        "n_image_clusters": len(set(item_to_cluster.values())),
        "axes_alignment": axes_manifest.get("alignment", {}),
        "effects": effect_rows,
        "contrasts": contrast_rows,
    }
    (output_dir / "local_readout_orthogonal_audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    def effect(direction: str, order: str) -> dict[str, Any]:
        return next(
            row
            for row in effect_rows
            if row["direction_type"] == direction and row["order"] == order
        )

    lines = [
        "# Held-out Local-Readout-Orthogonal E5 Audit",
        "",
        (
            "The paired-residual stress axis is projected outside the joint span "
            "of the original- and swapped-order local expected-margin gradients. "
            "Controls use the same per-trial removal energy as this orthogonal axis."
        ),
        "",
        f"- source items: `{len(item_to_cluster)}`",
        f"- image clusters: `{len(set(item_to_cluster.values()))}`",
        f"- alpha: `{alpha}`",
        "",
        "## Stress-direction margin damage",
        "",
        "| direction | order | n | damage [image-cluster 95% CI] |",
        "| --- | --- | ---: | ---: |",
    ]
    for direction in ("stress_pc1", "stress_orthogonal_local_readout"):
        for order in ("overall", "original", "swapped"):
            row = effect(direction, order)
            lines.append(
                f"| {direction} | {order} | {row['n_items']} | "
                f"{row['mean_margin_damage']:.6f} "
                f"[{row['ci_low_95_cluster']:.6f}, "
                f"{row['ci_high_95_cluster']:.6f}] |"
            )
    lines.extend(
        [
            "",
            "## Local-readout alignment",
            "",
            *[
                f"- {key}: `{value}`"
                for key, value in axes_manifest.get("alignment", {}).items()
            ],
            "",
            (
                "See `local_readout_orthogonal_contrasts.csv` for paired "
                "energy-matched control comparisons in each order."
            ),
            "",
        ]
    )
    (output_dir / "local_readout_orthogonal_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print("Held-out local-readout-orthogonal E5 audit complete.")
    for order in ("overall", "original", "swapped"):
        row = effect("stress_orthogonal_local_readout", order)
        print(
            f"- orthogonal stress {order}: {row['mean_margin_damage']:.6f} "
            f"CI=[{row['ci_low_95_cluster']:.6f}, "
            f"{row['ci_high_95_cluster']:.6f}]"
        )
    print(f"- output directory: {output_dir}")


def run(args: argparse.Namespace) -> None:
    config = base.read_config(args.config)
    split_cfg = config.get("heldout_split") or {}
    seed = int(split_cfg.get("seed", config.get("seed", 42)))
    discovery_fraction = float(split_cfg.get("discovery_fraction", 0.8))
    split_unit = str(split_cfg.get("split_unit", "image_id"))
    if split_unit != "image_id":
        raise ValueError("This confirmatory audit requires split_unit=image_id")

    subset = base.attach_resolved_image_paths(
        base.load_jsonl(Path(config["subset_path"])), config
    )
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
    discovery_images = {str(row["image_id"]) for row in discovery_records}
    evaluation_images = {str(row["image_id"]) for row in evaluation_records}
    if discovery_images & evaluation_images:
        raise AssertionError("Image leakage in local-readout audit split")

    vectors, metadata = base.load_e4_vectors(config)
    paired_directions, _offsets, paired_centers, estimator_audit = (
        paired_residual_mean_aware_bundle(
            vectors,
            metadata,
            discovery_ids,
            args.target_layer,
        )
    )
    axes = np.load(args.axes)
    required_axes = {
        "stress_axis",
        "stress_orthogonal_readout",
        "readout_original",
        "readout_swapped",
    }
    if not required_axes.issubset(axes.files):
        raise ValueError(
            f"Axes file lacks {sorted(required_axes - set(axes.files))}"
        )
    stress_axis = normalize(axes["stress_axis"])
    recomputed_stress = normalize(paired_directions["stress_pc1"])
    if abs(float(np.dot(stress_axis, recomputed_stress))) < 1.0 - 1e-5:
        raise ValueError("Axes file stress direction does not match this discovery split")
    if float(np.dot(stress_axis, recomputed_stress)) < 0:
        stress_axis = -stress_axis
    orthogonal_axis = normalize(axes["stress_orthogonal_readout"])
    readout_axes = {
        order: normalize(axes[f"readout_{order}"]) for order in ORDER_NAMES
    }
    axes_manifest_path = args.axes.parent / "local_readout_axes_audit.json"
    axes_manifest = json.loads(axes_manifest_path.read_text(encoding="utf-8"))
    if int(axes_manifest["target_layer"]) != int(args.target_layer):
        raise ValueError("Axes target layer does not match --target-layer")

    runtime = copy.deepcopy(config)
    runtime["output_dir"] = str(args.output_dir)
    runtime.setdefault("intervention", {})["primary_target_layer"] = args.target_layer
    runtime["intervention"]["secondary_target_layers"] = []
    runtime["intervention"]["control_layers"] = []
    runtime["intervention"]["alpha_values"] = [0.0, 1.0]
    runtime["intervention"]["preserve_residual_norm"] = True
    runtime.setdefault("samples", {}).setdefault("max_samples_per_group", {})[
        "strict_correct"
    ] = args.evaluation_items
    runtime.setdefault("reports", {})["write_plots"] = False
    runtime["reports"]["write_latex_tables"] = False
    runtime["overwrite"] = True

    selected_eval: list[dict[str, Any]] = [
        row for row in evaluation_records if str(row["subset_id"]) in evaluation_ids
    ]
    if len(selected_eval) > args.evaluation_items:
        selected_eval = base.deterministic_stratified_sample(
            selected_eval,
            args.evaluation_items,
            seed,
            ("stress_type",),
        )
    selected_eval_ids = {str(row["subset_id"]) for row in selected_eval}

    def choose_records(
        records: list[dict[str, Any]],
        behavior_labels: list[dict[str, Any]],
        _cfg: dict[str, Any],
        parsed_args: Any,
    ) -> list[dict[str, Any]]:
        mapping = {str(row["subset_id"]): row for row in behavior_labels}
        rows = [
            {**row, **mapping[str(row["subset_id"])]}
            for row in records
            if str(row.get("subset_id")) in selected_eval_ids
            and str(row.get("subset_id")) in mapping
            and mapping[str(row["subset_id"])].get("behavior_group") == "strict_correct"
        ]
        if parsed_args.debug_max_samples and len(rows) > parsed_args.debug_max_samples:
            rows = base.deterministic_stratified_sample(
                rows,
                parsed_args.debug_max_samples,
                seed,
                ("stress_type",),
            )
        return sorted(rows, key=lambda row: str(row["subset_id"]))

    def build_directions(
        _cfg: dict[str, Any],
        layers: list[int],
        cfg_hash: str,
        _parsed_args: Any = None,
    ) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
        if layers != [args.target_layer]:
            raise ValueError(f"Unexpected intervention layers: {layers}")
        rng = np.random.default_rng(seed)
        direction_map: dict[str, np.ndarray] = {}
        rows: list[dict[str, Any]] = []
        primary_axes = {
            "stress_pc1": stress_axis,
            "stress_orthogonal_local_readout": orthogonal_axis,
        }
        control_axes = {
            "preserve_pc1_energy_matched": normalize(
                paired_directions["preserve_pc1"]
            ),
            "lexical_pc1_energy_matched": normalize(
                paired_directions["lexical_pc1"]
            ),
        }
        random_axes = [
            normalize(rng.normal(size=len(stress_axis)).astype(np.float32))
            for _ in range(args.random_directions)
        ]
        for order in ORDER_NAMES:
            center = np.asarray(paired_centers[order], dtype=np.float32)
            q_id = f"layer{args.target_layer}_stress_orthogonal_local_readout_{order}"
            for direction_type, vector in primary_axes.items():
                direction_id = f"layer{args.target_layer}_{direction_type}_{order}"
                direction_map[direction_id] = vector
                rows.append(
                    {
                        "direction_id": direction_id,
                        "direction_type": direction_type,
                        "matching_order": order,
                        "layer": args.target_layer,
                        "vector_dim": len(vector),
                        "norm": float(np.linalg.norm(vector)),
                        "projection_offset": float(np.dot(center, vector)),
                        "projection_center": f"discovery_lexical_centroid_{order}",
                        "source_of_direction": "discovery_paired_residual_readout_audit",
                        "split_role": "discovery",
                        **estimator_audit,
                        "config_hash": cfg_hash,
                    }
                )
            readout = readout_axes[order]
            readout_id = f"layer{args.target_layer}_local_readout_gradient_{order}"
            direction_map[readout_id] = readout
            rows.append(
                {
                    "direction_id": readout_id,
                    "direction_type": "local_readout_gradient",
                    "matching_order": order,
                    "layer": args.target_layer,
                    "vector_dim": len(readout),
                    "norm": float(np.linalg.norm(readout)),
                    "projection_offset": float(np.dot(center, readout)),
                    "projection_center": f"discovery_lexical_centroid_{order}",
                    "source_of_direction": "discovery_local_expected_margin_gradient",
                    "split_role": "discovery",
                    "config_hash": cfg_hash,
                }
            )
            q_offset = float(np.dot(center, orthogonal_axis))
            for direction_type, vector in control_axes.items():
                direction_id = f"layer{args.target_layer}_{direction_type}_{order}"
                direction_map[direction_id] = vector
                rows.append(
                    {
                        "direction_id": direction_id,
                        "direction_type": direction_type,
                        "matching_order": order,
                        "layer": args.target_layer,
                        "vector_dim": len(vector),
                        "norm": float(np.linalg.norm(vector)),
                        "projection_offset": float(np.dot(center, vector)),
                        "projection_center": f"discovery_lexical_centroid_{order}",
                        "energy_match_reference_direction_id": q_id,
                        "energy_match_reference_projection_offset": q_offset,
                        "intervention_mode": "orthogonal_stress_energy_matched_projection",
                        "source_of_direction": "discovery_control_energy_matched_to_orthogonal_stress",
                        "split_role": "control",
                        "config_hash": cfg_hash,
                    }
                )
            for random_index, vector in enumerate(random_axes):
                direction_id = (
                    f"layer{args.target_layer}_random_energy_matched_"
                    f"{random_index:02d}_{order}"
                )
                direction_map[direction_id] = vector
                rows.append(
                    {
                        "direction_id": direction_id,
                        "direction_type": "random_energy_matched",
                        "matching_order": order,
                        "layer": args.target_layer,
                        "vector_dim": len(vector),
                        "norm": float(np.linalg.norm(vector)),
                        "projection_offset": float(np.dot(center, vector)),
                        "projection_center": f"discovery_lexical_centroid_{order}",
                        "energy_match_reference_direction_id": q_id,
                        "energy_match_reference_projection_offset": q_offset,
                        "intervention_mode": "orthogonal_stress_energy_matched_projection",
                        "source_of_direction": f"random_seed_{seed}",
                        "split_role": "control",
                        "config_hash": cfg_hash,
                    }
                )
        return rows, direction_map

    base_args = SimpleNamespace(
        config=str(args.config),
        overwrite=True,
        dry_run=False,
        debug_max_samples=args.debug_max_samples,
        include_groups="strict_correct",
        max_samples_per_group=f"strict_correct={args.evaluation_items}",
        target_layer=args.target_layer,
        target_layers=None,
        alpha_values="0.0,1.0",
        direction_types=None,
        n_random_directions=None,
        conditions="structured_stress_original,structured_stress_swapped",
        batch_size=args.batch_size,
        resume_raw=False,
        skip_control_layers=True,
        skip_lexical=False,
        model_alias=None,
    )
    original_parse_args = base.parse_args
    original_read_config = base.read_config
    original_choose_records = base.choose_records
    original_build_directions = base.build_pc1_directions
    original_status = base.determine_status
    base.parse_args = lambda: base_args
    base.read_config = lambda _path: copy.deepcopy(runtime)
    base.choose_records = choose_records
    base.build_pc1_directions = build_directions
    base.determine_status = lambda *_args, **_kwargs: "AUDIT_PENDING_SUMMARY"
    try:
        base.main()
    finally:
        base.parse_args = original_parse_args
        base.read_config = original_read_config
        base.choose_records = original_choose_records
        base.build_pc1_directions = original_build_directions
        base.determine_status = original_status

    raw_rows = base.load_jsonl(args.output_dir / "intervention_raw.jsonl")
    analyze(
        raw_rows=raw_rows,
        axes_manifest=axes_manifest,
        output_dir=args.output_dir,
        bootstrap_iterations=args.bootstrap_iterations,
        seed=seed,
    )
    split_manifest = [
        {
            "subset_id": row["subset_id"],
            "image_id": row.get("image_id"),
            "stress_type": row.get("stress_type"),
            "split": (
                "discovery"
                if str(row["subset_id"]) in discovery_ids
                else "evaluation"
            ),
            "used_for_gradient_axis": False,
            "used_for_intervention": str(row["subset_id"]) in selected_eval_ids,
        }
        for row in strict_records
    ]
    write_csv(args.output_dir / "local_readout_split_manifest.csv", split_manifest)
    (args.output_dir / "local_readout_run_manifest.json").write_text(
        json.dumps(
            {
                "config": str(args.config.resolve()),
                "axes": str(args.axes.resolve()),
                "target_layer": args.target_layer,
                "split_unit": split_unit,
                "discovery_items": len(discovery_ids),
                "evaluation_items_available": len(evaluation_ids),
                "evaluation_items_run": len(selected_eval_ids),
                "discovery_images": len(discovery_images),
                "evaluation_images": len(evaluation_images),
                "overlapping_images": len(discovery_images & evaluation_images),
                "random_directions": args.random_directions,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--axes", type=Path, required=True)
    parser.add_argument("--target-layer", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--evaluation-items", type=int, default=500)
    parser.add_argument("--random-directions", type=int, default=3)
    parser.add_argument("--bootstrap-iterations", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--debug-max-samples", type=int)
    args = parser.parse_args()
    if args.evaluation_items <= 0 or args.random_directions <= 0:
        parser.error("Evaluation items and random directions must be positive")
    run(args)


if __name__ == "__main__":
    main()
