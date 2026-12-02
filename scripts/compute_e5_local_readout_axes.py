#!/usr/bin/env python3
"""Estimate the paper's target-layer local A/B readout axes (Methods, Eq. 6).

The downstream decoder is nonlinear, so the relevant intermediate-layer
readout is the local gradient of the expected A/B margin with respect to the
target-layer pre-answer state.  This script estimates one mean normalized
gradient axis per option order using discovery images only, then orthogonalizes
the paired-residual stress axis against their joint span.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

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
    vector = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError("Cannot normalize a zero or non-finite vector")
    return vector / norm


def orthogonal_residual(
    vector: np.ndarray, axes: list[np.ndarray]
) -> tuple[np.ndarray, float, int]:
    vector = normalize(vector).astype(np.float64)
    matrix = np.stack([normalize(axis) for axis in axes], axis=1).astype(np.float64)
    u, singular_values, _ = np.linalg.svd(matrix, full_matrices=False)
    rank = int(np.sum(singular_values > 1e-7))
    basis = u[:, :rank]
    residual = vector - basis @ (basis.T @ vector)
    residual_norm = float(np.linalg.norm(residual))
    if residual_norm <= 1e-8:
        raise ValueError("Stress axis lies entirely in the local-readout span")
    return (residual / residual_norm).astype(np.float32), residual_norm, rank


def half_id(subset_id: str, seed: int) -> int:
    digest = hashlib.sha256(f"readout-half:{seed}:{subset_id}".encode()).digest()
    return int(digest[0] & 1)


def gradient_for_prompt(
    model: Any,
    image: Any,
    prompt_text: str,
    *,
    expected_choice: str,
    layer_id: int,
    a_id: int,
    b_id: int,
) -> tuple[np.ndarray, float, float]:
    import torch

    inputs = base.prepare_model_inputs(model, image, prompt_text)
    layers = base.find_transformer_layers(model._model)
    module_index = base.module_index_for_layer(layer_id, len(layers))
    captured: dict[str, Any] = {}

    def hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> Any:
        hidden = output[0] if isinstance(output, tuple) else output
        if hidden.ndim != 3:
            raise ValueError(f"Expected [batch, sequence, hidden], got {hidden.shape}")
        detached = hidden.detach().requires_grad_(True)
        captured["hidden"] = detached
        if isinstance(output, tuple):
            return (detached, *output[1:])
        return detached

    handle = layers[module_index].register_forward_hook(hook)
    try:
        outputs = model._model(**inputs)
        logits = outputs.logits[0, -1]
        sign = 1.0 if str(expected_choice).upper() == "A" else -1.0
        margin = sign * (logits[int(a_id)] - logits[int(b_id)])
        hidden = captured.get("hidden")
        if hidden is None:
            raise RuntimeError("Target-layer hook did not capture a hidden state")
        gradient = torch.autograd.grad(
            margin,
            hidden,
            retain_graph=False,
            create_graph=False,
            allow_unused=False,
        )[0][0, -1]
        vector = gradient.detach().float().cpu().numpy()
        return vector, float(torch.linalg.vector_norm(gradient).detach().float().cpu()), float(
            margin.detach().float().cpu()
        )
    finally:
        handle.remove()


def mean_axis(vectors: list[np.ndarray]) -> np.ndarray:
    if not vectors:
        raise ValueError("No gradients were collected")
    normalized = np.stack([normalize(vector) for vector in vectors], axis=0)
    return normalize(np.mean(normalized, axis=0))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    import csv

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


def run(args: argparse.Namespace) -> None:
    config = base.read_config(args.config)
    split_cfg = config.get("heldout_split") or {}
    seed = int(split_cfg.get("seed", config.get("seed", 42)))
    discovery_fraction = float(split_cfg.get("discovery_fraction", 0.8))
    split_unit = str(split_cfg.get("split_unit", "image_id"))
    if split_unit != "image_id":
        raise ValueError(
            "The confirmatory local-readout audit requires heldout_split.split_unit=image_id"
        )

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
    discovery_ids_all = {str(row["subset_id"]) for row in discovery_records}
    if len(discovery_records) > args.max_discovery_items:
        discovery_records = base.deterministic_stratified_sample(
            discovery_records,
            args.max_discovery_items,
            seed,
            ("stress_type",),
        )
    discovery_ids_gradient = {str(row["subset_id"]) for row in discovery_records}

    vectors, metadata = base.load_e4_vectors(config)
    (
        paired_directions,
        _paired_offsets,
        _paired_centers,
        estimator_audit,
    ) = paired_residual_mean_aware_bundle(
        vectors,
        metadata,
        discovery_ids_all,
        args.target_layer,
    )
    stress_axis = normalize(paired_directions["stress_pc1"])

    records_with_controls, _ = base.enrich_missing_controls(discovery_records, config)
    prompt_rows = [
        row
        for row in base.build_condition_rows(records_with_controls, config)
        if str(row.get("condition_name"))
        in {"structured_stress_original", "structured_stress_swapped"}
    ]
    prompt_rows.sort(key=lambda row: (str(row["subset_id"]), str(row["condition_name"])))
    expected_count = 2 * len(discovery_records)
    if len(prompt_rows) != expected_count:
        raise ValueError(
            f"Expected {expected_count} stress prompts, built {len(prompt_rows)}"
        )

    model_cfg = dict(config.get("model", {}) or {})
    model = base.resolve_generative_model(model_cfg)
    model.load()
    model._model.eval()
    for parameter in model._model.parameters():
        parameter.requires_grad_(False)
    a_id, b_id, token_warning = base.ab_token_ids(model)
    if a_id is None or b_id is None:
        raise ValueError(f"Cannot resolve A/B token ids: {token_warning}")

    gradients: dict[str, list[np.ndarray]] = defaultdict(list)
    gradient_rows: list[dict[str, Any]] = []
    for index, row in enumerate(prompt_rows, start=1):
        order = "original" if str(row["condition_name"]).endswith("_original") else "swapped"
        image = base.load_image(row["image_path"])
        gradient, gradient_norm, baseline_margin = gradient_for_prompt(
            model,
            image,
            str(row["prompt_text"]),
            expected_choice=str(row["expected_choice"]),
            layer_id=args.target_layer,
            a_id=int(a_id),
            b_id=int(b_id),
        )
        gradients[order].append(gradient)
        gradient_rows.append(
            {
                "subset_id": row["subset_id"],
                "image_id": row.get("image_id"),
                "stress_type": row.get("stress_type"),
                "order": order,
                "target_layer": args.target_layer,
                "gradient_norm": gradient_norm,
                "baseline_expected_margin": baseline_margin,
                "cosine_with_stress_axis": float(
                    np.dot(normalize(gradient), stress_axis)
                ),
                "split_half": half_id(str(row["subset_id"]), seed),
            }
        )
        if index % max(1, args.progress_every) == 0 or index == len(prompt_rows):
            print(f"local-readout gradients: {index}/{len(prompt_rows)}", flush=True)

    readout_axes = {order: mean_axis(gradients[order]) for order in ORDER_NAMES}
    orthogonal_axis, remaining_norm_ratio, readout_span_rank = orthogonal_residual(
        stress_axis,
        [readout_axes[order] for order in ORDER_NAMES],
    )
    half_axes: dict[str, dict[int, np.ndarray]] = {}
    for order in ORDER_NAMES:
        half_axes[order] = {}
        order_rows = [row for row in gradient_rows if row["order"] == order]
        order_vectors = gradients[order]
        for split_half in (0, 1):
            selected = [
                vector
                for row, vector in zip(order_rows, order_vectors, strict=True)
                if int(row["split_half"]) == split_half
            ]
            half_axes[order][split_half] = mean_axis(selected)

    alignment = {
        "stress_vs_readout_original": float(
            np.dot(stress_axis, readout_axes["original"])
        ),
        "stress_vs_readout_swapped": float(
            np.dot(stress_axis, readout_axes["swapped"])
        ),
        "readout_original_vs_swapped": float(
            np.dot(readout_axes["original"], readout_axes["swapped"])
        ),
        "orthogonal_stress_vs_readout_original": float(
            np.dot(orthogonal_axis, readout_axes["original"])
        ),
        "orthogonal_stress_vs_readout_swapped": float(
            np.dot(orthogonal_axis, readout_axes["swapped"])
        ),
        "readout_original_split_half_overlap": float(
            np.dot(half_axes["original"][0], half_axes["original"][1])
        ),
        "readout_swapped_split_half_overlap": float(
            np.dot(half_axes["swapped"][0], half_axes["swapped"][1])
        ),
        "stress_remaining_norm_after_readout_projection": remaining_norm_ratio,
        "readout_span_rank": readout_span_rank,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output_dir / "local_readout_axes.npz",
        stress_axis=stress_axis,
        stress_orthogonal_readout=orthogonal_axis,
        readout_original=readout_axes["original"],
        readout_swapped=readout_axes["swapped"],
    )
    write_csv(args.output_dir / "local_readout_gradient_audit.csv", gradient_rows)
    manifest = {
        "audit_name": "target_layer_local_ab_readout_gradient_v1",
        "definition": (
            "gradient of the expected A/B logit margin with respect to the "
            "target-layer pre-answer hidden state"
        ),
        "config": str(args.config.resolve()),
        "target_layer": args.target_layer,
        "split_unit": split_unit,
        "seed": seed,
        "discovery_fraction": discovery_fraction,
        "discovery_items_all_for_stress_axis": len(discovery_ids_all),
        "discovery_items_for_gradient_axis": len(discovery_ids_gradient),
        "evaluation_items_available": len(evaluation_records),
        "gradient_prompts": len(prompt_rows),
        "model_alias": model_cfg.get("model_alias"),
        "ab_token_ids": {"A": int(a_id), "B": int(b_id)},
        "ab_token_warning": token_warning,
        "paired_residual_estimator_audit": estimator_audit,
        "alignment": alignment,
    }
    (args.output_dir / "local_readout_axes_audit.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    lines = [
        "# Local A/B Readout Alignment Audit",
        "",
        (
            "The readout axis is the mean normalized local gradient of the expected "
            "A/B margin with respect to the target-layer pre-answer state."
        ),
        "",
        f"- model: `{model_cfg.get('model_alias')}`",
        f"- target layer: `{args.target_layer}`",
        f"- split unit: `{split_unit}`",
        f"- discovery items used for the gradient: `{len(discovery_ids_gradient)}`",
        f"- gradient prompts: `{len(prompt_rows)}`",
        "",
        "## Alignment",
        "",
        *[f"- {key}: `{value}`" for key, value in alignment.items()],
        "",
        (
            "The orthogonal stress axis is computed by removing the joint span of "
            "the original- and swapped-order local readout axes."
        ),
        "",
    ]
    (args.output_dir / "local_readout_axes_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print("Local readout axes complete.")
    for key, value in alignment.items():
        print(f"- {key}: {value}")
    print(f"- output directory: {args.output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--target-layer", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-discovery-items", type=int, default=512)
    parser.add_argument("--progress-every", type=int, default=25)
    args = parser.parse_args()
    if args.max_discovery_items <= 1:
        parser.error("--max-discovery-items must exceed one")
    run(args)


if __name__ == "__main__":
    main()
