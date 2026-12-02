#!/usr/bin/env python3
"""Run same-item, order-matched activation patching for public S3E data."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from run_s3e_e2_behavior_latent_decoupling import create_behavior_pair_labels, validate_subset_behavior_alignment  # noqa: E402
from run_s3e_e2b_pairwise_decision_probe import ab_token_ids, resolve_generative_model  # noqa: E402
from run_s3e_e3_stress_specificity import build_condition_rows, mean  # noqa: E402
from run_s3e_e5_layer_direction_intervention import (  # noqa: E402
    expected_margin,
    find_transformer_layers,
    logits_for_ab,
    module_index_for_layer,
    predicted_choice_from_logits,
    prepare_model_inputs,
)
from run_s3e_sanity_checks import (  # noqa: E402
    attach_resolved_image_paths,
    deterministic_stratified_sample,
    load_image,
    load_jsonl,
    read_config,
    write_csv,
    write_jsonl,
)


PATCH_TYPES = (
    "same_item_preserve",
    "shuffled_preserve",
    "identity_surface",
    "random_norm_matched",
    "noop",
)


def batched(items: list[Any], batch_size: int) -> Iterable[list[Any]]:
    for start in range(0, len(items), max(1, batch_size)):
        yield items[start : start + max(1, batch_size)]


def interpolate_patch(receiver: np.ndarray, donor: np.ndarray, alpha: float) -> np.ndarray:
    receiver = np.asarray(receiver, dtype=np.float32)
    donor = np.asarray(donor, dtype=np.float32)
    if receiver.shape != donor.shape:
        raise ValueError(f"Receiver/donor shape mismatch: {receiver.shape} vs {donor.shape}")
    return (receiver + float(alpha) * (donor - receiver)).astype(np.float32)


def random_norm_matched_patch(
    receiver: np.ndarray,
    donor: np.ndarray,
    *,
    alpha: float,
    seed: int,
) -> np.ndarray:
    receiver = np.asarray(receiver, dtype=np.float32)
    delta_norm = float(np.linalg.norm(np.asarray(donor, dtype=np.float32) - receiver))
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=receiver.shape).astype(np.float32)
    direction_norm = float(np.linalg.norm(direction))
    if direction_norm <= 0:
        raise ValueError("Random control produced zero direction")
    return (receiver + float(alpha) * delta_norm * direction / direction_norm).astype(np.float32)


def build_triplets(records: list[dict[str, Any]], config: dict[str, Any]) -> list[dict[str, Any]]:
    prompt_rows = build_condition_rows(records, config)
    lookup = {(str(row["subset_id"]), str(row["condition_name"])): row for row in prompt_rows}
    triplets: list[dict[str, Any]] = []
    for record in records:
        sample_id = str(record["subset_id"])
        for order, stress_name, preserve_name, identity_name in (
            ("original", "structured_stress_original", "preserve_original", "lexical_original"),
            ("swapped", "structured_stress_swapped", "preserve_swapped", "lexical_swapped"),
        ):
            required = [lookup.get((sample_id, name)) for name in (stress_name, preserve_name, identity_name)]
            if any(row is None for row in required):
                raise ValueError(f"Missing stress/preserve/identity prompt for {sample_id}:{order}")
            stress_row, preserve_row, identity_row = required
            triplets.append(
                {
                    **stress_row,
                    "order": order,
                    "receiver_prompt": stress_row["prompt_text"],
                    "preserve_prompt": preserve_row["prompt_text"],
                    "identity_prompt": identity_row["prompt_text"],
                }
            )
    return triplets


def shuffled_donor_indices(triplets: list[dict[str, Any]], seed: int) -> list[int]:
    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, row in enumerate(triplets):
        groups[(str(row.get("order")), str(row.get("stress_type")))].append(index)
    mapping = list(range(len(triplets)))
    for key, indices in sorted(groups.items()):
        rng = random.Random(f"{seed}:{key}")
        shuffled = list(indices)
        rng.shuffle(shuffled)
        if len(shuffled) < 2:
            continue
        donors = shuffled[1:] + shuffled[:1]
        for receiver, donor in zip(shuffled, donors):
            mapping[receiver] = donor
    return mapping


def _forward_capture_batch(
    model: Any,
    images: list[Any],
    prompts: list[str],
    layer_id: int,
) -> tuple[np.ndarray, np.ndarray]:
    import torch

    inputs = prepare_model_inputs(model, images, prompts)
    layers = find_transformer_layers(model._model)
    module_index = module_index_for_layer(layer_id, len(layers))
    captured: dict[str, Any] = {}

    def hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> Any:
        hidden = output[0] if isinstance(output, tuple) else output
        captured["tokens"] = hidden[:, -1, :].detach().float().cpu().numpy()
        return output

    handle = layers[module_index].register_forward_hook(hook)
    try:
        with torch.no_grad():
            outputs = model._model(**inputs)
        logits = outputs.logits[:, -1, :]
        if str(logits.dtype).endswith("bfloat16"):
            logits = logits.float()
        if "tokens" not in captured:
            raise RuntimeError("Activation capture hook did not run")
        return logits.detach().cpu().numpy(), np.asarray(captured["tokens"], dtype=np.float32)
    finally:
        handle.remove()


def _forward_replace_batch(
    model: Any,
    images: list[Any],
    prompts: list[str],
    layer_id: int,
    replacements: np.ndarray,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    import torch

    inputs = prepare_model_inputs(model, images, prompts)
    layers = find_transformer_layers(model._model)
    module_index = module_index_for_layer(layer_id, len(layers))
    audits: list[dict[str, float]] = []

    def hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> Any:
        hidden = output[0] if isinstance(output, tuple) else output
        replacement = torch.as_tensor(replacements, device=hidden.device, dtype=hidden.dtype)
        token = hidden[:, -1, :]
        before = torch.linalg.vector_norm(token, dim=-1)
        after = torch.linalg.vector_norm(replacement, dim=-1)
        hidden = hidden.clone()
        hidden[:, -1, :] = replacement
        audits.extend(
            {"activation_norm_before": float(x), "activation_norm_after": float(y)}
            for x, y in zip(before.detach().float().cpu(), after.detach().float().cpu(), strict=True)
        )
        if isinstance(output, tuple):
            return (hidden, *output[1:])
        return hidden

    handle = layers[module_index].register_forward_hook(hook)
    try:
        with torch.no_grad():
            outputs = model._model(**inputs)
        logits = outputs.logits[:, -1, :]
        if str(logits.dtype).endswith("bfloat16"):
            logits = logits.float()
        return logits.detach().cpu().numpy(), audits
    finally:
        handle.remove()


def _margin_fields(logits: np.ndarray, a_id: int, b_id: int, expected_choice_value: str) -> dict[str, Any]:
    logit_a, logit_b = logits_for_ab(logits, a_id, b_id)
    return {
        "logit_A": logit_a,
        "logit_B": logit_b,
        "expected_margin": expected_margin(logit_a, logit_b, expected_choice_value),
        "choice": predicted_choice_from_logits(logit_a, logit_b),
    }


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, int, float], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(str(row["patch_type"]), int(row["target_layer"]), float(row["alpha"]))].append(row)
    summaries = []
    for (patch_type, layer, alpha), items in sorted(groups.items()):
        summaries.append(
            {
                "patch_type": patch_type,
                "target_layer": layer,
                "alpha": alpha,
                "n_rows": len(items),
                "mean_margin_rescue": mean(row.get("margin_rescue") for row in items),
                "mean_abs_margin_change": mean(abs(float(row["margin_rescue"])) for row in items),
                "choice_flip_rate": mean(bool(row.get("choice_flipped")) for row in items),
                "mean_relative_norm_change": mean(row.get("relative_norm_change") for row in items),
            }
        )
    return summaries


def bootstrap_contrasts(
    rows: list[dict[str, Any]],
    *,
    samples: int = 1000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    item_values: dict[tuple[int, float, str, str], list[float]] = defaultdict(list)
    for row in rows:
        item_values[
            (
                int(row["target_layer"]),
                float(row["alpha"]),
                str(row["patch_type"]),
                str(row["subset_id"]),
            )
        ].append(float(row["margin_rescue"]))
    item_means = {key: float(np.mean(values)) for key, values in item_values.items()}
    layer_alphas = sorted({(key[0], key[1]) for key in item_means})
    rng = np.random.default_rng(seed)
    output = []
    for layer, alpha in layer_alphas:
        same = {
            key[3]: value
            for key, value in item_means.items()
            if key[:3] == (layer, alpha, "same_item_preserve")
        }
        for control_type in ("shuffled_preserve", "random_norm_matched", "identity_surface", "noop"):
            control = {
                key[3]: value
                for key, value in item_means.items()
                if key[:3] == (layer, alpha, control_type)
            }
            common = sorted(set(same) & set(control))
            if not common:
                continue
            differences = np.asarray([same[item] - control[item] for item in common], dtype=np.float64)
            boot = np.empty(samples, dtype=np.float64)
            for index in range(samples):
                draw = rng.integers(0, len(differences), size=len(differences))
                boot[index] = float(np.mean(differences[draw]))
            output.append(
                {
                    "target_layer": layer,
                    "alpha": alpha,
                    "control_type": control_type,
                    "n_source_items": len(common),
                    "same_item_mean_margin_rescue": float(np.mean([same[item] for item in common])),
                    "control_mean_margin_rescue": float(np.mean([control[item] for item in common])),
                    "excess_margin_rescue": float(np.mean(differences)),
                    "ci_low_95": float(np.quantile(boot, 0.025)),
                    "ci_high_95": float(np.quantile(boot, 0.975)),
                    "pct_items_excess_gt0": float(np.mean(differences > 0)),
                }
            )
    return output


def run_patching(
    triplets: list[dict[str, Any]],
    config: dict[str, Any],
    *,
    target_layer: int,
    alpha_values: list[float],
    batch_size: int,
) -> list[dict[str, Any]]:
    model = resolve_generative_model(dict(config.get("model") or {}))
    model.load()
    a_id, b_id, _ = ab_token_ids(model)
    if a_id is None or b_id is None:
        raise RuntimeError("Could not resolve single-token A/B logits")

    receiver_tokens: list[np.ndarray] = []
    preserve_tokens: list[np.ndarray] = []
    identity_tokens: list[np.ndarray] = []
    baseline_fields: list[dict[str, Any]] = []
    for batch in batched(triplets, batch_size):
        images = [load_image(row["image_path"]) for row in batch]
        receiver_logits, receiver = _forward_capture_batch(
            model, images, [row["receiver_prompt"] for row in batch], target_layer
        )
        _, preserve = _forward_capture_batch(
            model, images, [row["preserve_prompt"] for row in batch], target_layer
        )
        _, identity = _forward_capture_batch(
            model, images, [row["identity_prompt"] for row in batch], target_layer
        )
        receiver_tokens.extend(receiver)
        preserve_tokens.extend(preserve)
        identity_tokens.extend(identity)
        baseline_fields.extend(
            _margin_fields(logits, a_id, b_id, str(row["expected_choice"]))
            for row, logits in zip(batch, receiver_logits, strict=True)
        )

    receiver_array = np.asarray(receiver_tokens, dtype=np.float32)
    preserve_array = np.asarray(preserve_tokens, dtype=np.float32)
    identity_array = np.asarray(identity_tokens, dtype=np.float32)
    shuffled_indices = shuffled_donor_indices(triplets, int(config.get("seed", 42)))
    rows: list[dict[str, Any]] = []
    for patch_type in PATCH_TYPES:
        for alpha in alpha_values:
            if patch_type == "same_item_preserve":
                replacements = np.asarray(
                    [interpolate_patch(r, d, alpha) for r, d in zip(receiver_array, preserve_array, strict=True)]
                )
            elif patch_type == "shuffled_preserve":
                replacements = np.asarray(
                    [interpolate_patch(receiver_array[i], preserve_array[shuffled_indices[i]], alpha) for i in range(len(triplets))]
                )
            elif patch_type == "identity_surface":
                replacements = np.asarray(
                    [interpolate_patch(r, d, alpha) for r, d in zip(receiver_array, identity_array, strict=True)]
                )
            elif patch_type == "random_norm_matched":
                replacements = np.asarray(
                    [
                        random_norm_matched_patch(
                            receiver_array[i],
                            preserve_array[i],
                            alpha=alpha,
                            seed=int(config.get("seed", 42)) + i,
                        )
                        for i in range(len(triplets))
                    ]
                )
            else:
                replacements = receiver_array.copy()

            for indices in batched(list(range(len(triplets))), batch_size):
                batch = [triplets[i] for i in indices]
                images = [load_image(row["image_path"]) for row in batch]
                logits_matrix, audits = _forward_replace_batch(
                    model,
                    images,
                    [row["receiver_prompt"] for row in batch],
                    target_layer,
                    replacements[indices],
                )
                for local, (item_index, prompt_row, logits, audit) in enumerate(
                    zip(indices, batch, logits_matrix, audits, strict=True)
                ):
                    baseline = baseline_fields[item_index]
                    patched = _margin_fields(logits, a_id, b_id, str(prompt_row["expected_choice"]))
                    before_norm = audit["activation_norm_before"]
                    after_norm = audit["activation_norm_after"]
                    rows.append(
                        {
                            "subset_id": prompt_row["subset_id"],
                            "source": prompt_row.get("source"),
                            "stress_type": prompt_row.get("stress_type"),
                            "order": prompt_row["order"],
                            "target_layer": target_layer,
                            "patch_type": patch_type,
                            "alpha": alpha,
                            "baseline_expected_margin": baseline["expected_margin"],
                            "patched_expected_margin": patched["expected_margin"],
                            "margin_rescue": float(patched["expected_margin"] - baseline["expected_margin"]),
                            "baseline_choice": baseline["choice"],
                            "patched_choice": patched["choice"],
                            "choice_flipped": baseline["choice"] != patched["choice"],
                            "activation_norm_before": before_norm,
                            "activation_norm_after": after_norm,
                            "relative_norm_change": None if before_norm <= 0 else (after_norm - before_norm) / before_norm,
                            "shuffled_donor_subset_id": (
                                triplets[shuffled_indices[item_index]]["subset_id"]
                                if patch_type == "shuffled_preserve"
                                else None
                            ),
                        }
                    )
    return rows


def parse_float_list(value: str) -> list[float]:
    return [float(part.strip()) for part in value.split(",") if part.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--target-layer", type=int, default=None)
    parser.add_argument("--alpha-values", default=None)
    parser.add_argument("--debug-max-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    config = read_config(Path(args.config))
    target_layer = args.target_layer
    if target_layer is None:
        target_layer = config.get("intervention", {}).get("target_layer")
    if target_layer is None:
        raise ValueError("A public-E4-selected layer is required via --target-layer")
    alpha_values = parse_float_list(args.alpha_values) if args.alpha_values else list(
        config.get("intervention", {}).get("alpha_values", [0.0, 0.5, 1.0])
    )
    subset = attach_resolved_image_paths(load_jsonl(Path(config["subset_path"])), config)
    behavior = load_jsonl(Path(config["e1_behavior_path"]))
    validate_subset_behavior_alignment(subset, behavior, True)
    labels = {row["subset_id"]: row for row in create_behavior_pair_labels(behavior)}
    records = [{**row, **labels[row["subset_id"]]} for row in subset if row.get("subset_id") in labels]
    records = [row for row in records if row.get("behavior_group") == "strict_correct"]
    max_samples = args.debug_max_samples or config.get("samples", {}).get("max_samples")
    if max_samples and len(records) > int(max_samples):
        records = deterministic_stratified_sample(
            records, int(max_samples), int(config.get("seed", 42)), ("stress_type",)
        )
    triplets = build_triplets(records, config)
    print(f"Strict-correct items: {len(records)}")
    print(f"Order-matched patch triplets: {len(triplets)}")
    print(f"Target layer: {target_layer}")
    if args.dry_run:
        return 0
    raw_rows = run_patching(
        triplets,
        config,
        target_layer=int(target_layer),
        alpha_values=alpha_values,
        batch_size=int(args.batch_size or config.get("intervention", {}).get("batch_size", 2)),
    )
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "same_item_activation_patching_raw.jsonl"
    summary_path = output_dir / "same_item_activation_patching_summary.csv"
    contrast_path = output_dir / "same_item_activation_patching_contrasts.csv"
    if not args.overwrite and (raw_path.exists() or summary_path.exists() or contrast_path.exists()):
        raise FileExistsError("Patching outputs exist; pass --overwrite")
    write_jsonl(raw_path, raw_rows)
    write_csv(summary_path, summarize(raw_rows))
    write_csv(
        contrast_path,
        bootstrap_contrasts(
            raw_rows,
            samples=int(config.get("analysis", {}).get("bootstrap_samples", 1000)),
            seed=int(config.get("seed", 42)),
        ),
    )
    print(f"Raw: {raw_path}")
    print(f"Summary: {summary_path}")
    print(f"Contrasts: {contrast_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
