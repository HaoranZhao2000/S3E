#!/usr/bin/env python3
"""Run E2.5: latent signal audit and task-aligned representation diagnostic."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import yaml
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from run_s3e_sanity_checks import (  # noqa: E402
    as_bool,
    attach_resolved_image_paths,
    deterministic_stratified_sample,
    ensure_writable,
    load_image,
    load_jsonl,
    read_config,
    write_csv,
    write_jsonl,
)
from run_s3e_e2_behavior_latent_decoupling import (  # noqa: E402
    compression_row,
    cosine_distance,
    create_behavior_pair_labels,
    git_commit_hash,
    l2_distance,
    prompt_hash,
    resolve_model,
    validate_subset_behavior_alignment,
    write_json,
)


CONDITION_LABELS = {"positive": "Yes", "preserve": "Yes", "stress": "No"}
AUDIT_FIELDS = [
    "subset_id",
    "source",
    "stress_type",
    "behavior_group",
    "condition",
    "prompt_variant",
    "caption_text",
    "caption_hash",
    "prompt_hash",
    "token_count_total",
    "token_count_caption_estimated",
    "caption_token_start",
    "caption_token_end",
    "caption_span_found",
    "caption_span_confidence",
    "token_ids_hash",
    "image_id",
    "image_path",
]


def progress_enabled(args: argparse.Namespace) -> bool:
    return not getattr(args, "dry_run", False) and not getattr(args, "no_progress", False) and sys.stderr.isatty()


def output_paths(output_dir: Path, write_plots: bool = True) -> dict[str, Path]:
    paths = {
        "prompt_token_audit": output_dir / "prompt_token_audit.csv",
        "diagnostic_latent_metrics": output_dir / "diagnostic_latent_metrics.csv",
        "logit_margin_diagnostics": output_dir / "logit_margin_diagnostics.csv",
        "representation_site_ranking": output_dir / "representation_site_ranking.csv",
        "recommended_config": output_dir / "recommended_e2_rerun_config.yaml",
        "report": output_dir / "e25_latent_signal_audit_report.md",
        "metadata": output_dir / "run_metadata.json",
        "vectors": output_dir / "latent_vectors" / "diagnostic_vectors.npy",
        "vector_metadata": output_dir / "latent_vectors" / "diagnostic_vectors_metadata.jsonl",
    }
    if write_plots:
        paths.update(
            {
                "plot_distance_gap": output_dir / "plots" / "distance_gap_by_representation_site.png",
                "plot_logit_margin": output_dir / "plots" / "logit_margin_by_condition.png",
                "plot_layerwise_gap": output_dir / "plots" / "layerwise_distance_gap_best_site.png",
                "plot_pc1_gap": output_dir / "plots" / "pc1_gap_by_site.png",
            }
        )
    return paths


def sha1_text(value: Any) -> str:
    return hashlib.sha1(str(value or "").encode("utf-8")).hexdigest()[:16]


def hash_token_ids(token_ids: list[int]) -> str:
    return sha1_text(",".join(str(token_id) for token_id in token_ids))


def enabled_prompt_variants(config: dict[str, Any], requested: str | None = None) -> dict[str, dict[str, Any]]:
    variants = {}
    for name, cfg in (config.get("prompt_variants", {}) or {}).items():
        if requested and name != requested:
            continue
        if as_bool((cfg or {}).get("enabled", False)):
            variants[name] = dict(cfg or {})
    if not variants:
        raise ValueError("No prompt variants enabled for E2.5")
    return variants


def find_subsequence(sequence: list[int], subsequence: list[int]) -> tuple[int | None, int | None, bool]:
    if not subsequence:
        return None, None, False
    n = len(subsequence)
    for start in range(0, len(sequence) - n + 1):
        if sequence[start : start + n] == subsequence:
            return start, start + n, True
    return None, None, False


def approximate_caption_span(prompt: str, caption: str, token_ids: list[int]) -> tuple[int | None, int | None, bool, float]:
    start_char = prompt.find(caption)
    if start_char < 0 or not token_ids:
        return None, None, False, 0.0
    frac_start = start_char / max(1, len(prompt))
    frac_end = (start_char + len(caption)) / max(1, len(prompt))
    start = max(0, min(len(token_ids) - 1, round(frac_start * len(token_ids))))
    end = max(start + 1, min(len(token_ids), round(frac_end * len(token_ids))))
    return start, end, False, 0.35


def get_tokenizer(model: Any) -> Any | None:
    processor = getattr(model, "_processor", None)
    if processor is not None and getattr(processor, "tokenizer", None) is not None:
        return processor.tokenizer
    return getattr(model, "_tokenizer", None)


def tokenize_text(model: Any | None, text: str) -> list[int]:
    if model is not None:
        tokenizer = get_tokenizer(model)
        if tokenizer is not None:
            try:
                return list(tokenizer.encode(text, add_special_tokens=False))
            except Exception:
                pass
    return [abs(hash(token)) % 32000 for token in text.split()]


def decode_token(model: Any, token_id: int) -> str:
    tokenizer = get_tokenizer(model)
    if tokenizer is None:
        return str(token_id)
    try:
        return str(tokenizer.decode([token_id])).strip()
    except Exception:
        return str(token_id)


def token_id_for_label(model: Any, label: str) -> int | None:
    ids = tokenize_text(model, " " + label)
    if not ids:
        ids = tokenize_text(model, label)
    return ids[0] if ids else None


def build_single_prompt(template: str, caption: str) -> str:
    return template.format(caption=caption)


def build_ab_prompt(template: str, positive: str, stress: str, swapped: bool = False) -> tuple[str, str, str, str]:
    if swapped:
        caption_a, caption_b = stress, positive
        expected = "B"
    else:
        caption_a, caption_b = positive, stress
        expected = "A"
    return template.format(caption_A=caption_a, caption_B=caption_b), caption_a, caption_b, expected


def build_prompt_records(records: list[dict[str, Any]], config: dict[str, Any], prompt_variant: str | None = None) -> list[dict[str, Any]]:
    variants = enabled_prompt_variants(config, prompt_variant)
    behavior_by_id = {row["subset_id"]: row for row in records}
    prompt_rows: list[dict[str, Any]] = []
    conditions = list(config.get("conditions", ["positive", "preserve", "stress"]))
    for row in records:
        for name, cfg in variants.items():
            if name == "ab_pair_prompt":
                template = str(cfg["template"])
                if as_bool(cfg.get("use_e1_original_order", True)):
                    prompt_text, caption_a, caption_b, expected = build_ab_prompt(template, row["positive_caption"], row["stress_caption"], swapped=False)
                    prompt_rows.append({**base_prompt_row(row, name, "ab_original", caption_a), "prompt_text": prompt_text, "caption_A": caption_a, "caption_B": caption_b, "expected_choice": expected})
                if as_bool(cfg.get("use_e1_swapped_order", True)):
                    prompt_text, caption_a, caption_b, expected = build_ab_prompt(template, row["positive_caption"], row["stress_caption"], swapped=True)
                    prompt_rows.append({**base_prompt_row(row, name, "ab_swapped", caption_b), "prompt_text": prompt_text, "caption_A": caption_a, "caption_B": caption_b, "expected_choice": expected})
                continue
            template = str(cfg["template"])
            for condition in conditions:
                caption = str(row.get(f"{condition}_caption") or "")
                if not caption:
                    continue
                prompt_rows.append(
                    {
                        **base_prompt_row(row, name, condition, caption),
                        "prompt_text": build_single_prompt(template, caption),
                    }
                )
    return prompt_rows


def base_prompt_row(row: dict[str, Any], prompt_variant: str, condition: str, caption: str) -> dict[str, Any]:
    return {
        "subset_id": row["subset_id"],
        "original_sample_id": row.get("original_sample_id"),
        "source": row.get("source"),
        "stress_type": row.get("stress_type"),
        "behavior_group": row.get("behavior_group"),
        "condition": condition,
        "prompt_variant": prompt_variant,
        "caption_text": caption,
        "caption_hash": sha1_text(caption),
        "image_id": row.get("image_id"),
        "image_path": row.get("image_path"),
    }


def make_token_audit_row(prompt_row: dict[str, Any], token_ids: list[int], caption_token_ids: list[int]) -> dict[str, Any]:
    start, end, found = find_subsequence(token_ids, caption_token_ids)
    confidence = 1.0 if found else 0.0
    if not found:
        start, end, found_exact, confidence = approximate_caption_span(
            str(prompt_row.get("prompt_text") or ""),
            str(prompt_row.get("caption_text") or ""),
            token_ids,
        )
        found = found_exact
    return {
        "subset_id": prompt_row.get("subset_id"),
        "source": prompt_row.get("source"),
        "stress_type": prompt_row.get("stress_type"),
        "behavior_group": prompt_row.get("behavior_group"),
        "condition": prompt_row.get("condition"),
        "prompt_variant": prompt_row.get("prompt_variant"),
        "caption_text": prompt_row.get("caption_text"),
        "caption_hash": prompt_row.get("caption_hash"),
        "prompt_hash": prompt_hash(str(prompt_row.get("prompt_text") or "")),
        "token_count_total": len(token_ids),
        "token_count_caption_estimated": len(caption_token_ids),
        "caption_token_start": start,
        "caption_token_end": end,
        "caption_span_found": bool(found),
        "caption_span_confidence": confidence,
        "token_ids_hash": hash_token_ids(token_ids),
        "image_id": prompt_row.get("image_id"),
        "image_path": prompt_row.get("image_path"),
    }


def audit_prompt_tokens(prompt_rows: list[dict[str, Any]], model: Any | None = None) -> list[dict[str, Any]]:
    rows = []
    for row in prompt_rows:
        prompt_text = str(row.get("prompt_text") or "")
        caption_text = str(row.get("caption_text") or "")
        token_ids = tokenize_text(model, prompt_text)
        caption_ids = tokenize_text(model, caption_text)
        rows.append(make_token_audit_row(row, token_ids, caption_ids))
    return rows


def centered_cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    a_centered = a - float(np.mean(a))
    b_centered = b - float(np.mean(b))
    return cosine_distance(a_centered, b_centered)


def pool_site(array: np.ndarray, site: str, audit_row: dict[str, Any]) -> np.ndarray:
    if array.ndim == 1:
        return array.astype(np.float32, copy=False)
    if site in {"last_token", "final_prompt_token", "pre_answer_token", "generated_answer_token"}:
        return array[-1].astype(np.float32, copy=False)
    if site in {"mean_text_tokens", "mean_all_tokens"}:
        return array.mean(axis=0).astype(np.float32, copy=False)
    if site == "caption_span":
        start = audit_row.get("caption_token_start")
        end = audit_row.get("caption_token_end")
        if start is None or end is None:
            return array.mean(axis=0).astype(np.float32, copy=False)
        start_i = max(0, min(int(start), array.shape[0] - 1))
        end_i = max(start_i + 1, min(int(end), array.shape[0]))
        return array[start_i:end_i].mean(axis=0).astype(np.float32, copy=False)
    raise ValueError(f"Unknown representation site: {site}")


def next_token_logits(model: Any, image: Any, prompt_text: str) -> np.ndarray | None:
    try:
        model.load()
        inputs = model._prepare_inputs(image=image, text=prompt_text, add_generation_prompt=True)
        import torch

        with torch.no_grad():
            outputs = model._model(**inputs)
        logits = outputs.logits[0, -1]
        if getattr(logits, "dtype", None) is not None and str(logits.dtype).endswith("bfloat16"):
            logits = logits.float()
        return logits.detach().cpu().numpy()
    except Exception:
        return None


def logit_margin(logits: np.ndarray | None, positive_id: int | None, negative_id: int | None) -> tuple[float | None, float | None, float | None]:
    if logits is None or positive_id is None or negative_id is None:
        return None, None, None
    if positive_id >= len(logits) or negative_id >= len(logits):
        return None, None, None
    positive = float(logits[positive_id])
    negative = float(logits[negative_id])
    return positive, negative, positive - negative


def yes_no_logit_margin(logits: np.ndarray | None, yes_id: int | None, no_id: int | None, condition: str) -> dict[str, Any]:
    yes_logit, no_logit, margin = logit_margin(logits, yes_id, no_id)
    expected = CONDITION_LABELS.get(condition)
    expected_margin = None
    if margin is not None:
        expected_margin = margin if expected == "Yes" else -margin
    return {
        "yes_logit": yes_logit,
        "no_logit": no_logit,
        "yes_no_margin": margin,
        "expected_label": expected,
        "expected_margin": expected_margin,
    }


def ab_logit_margin(logits: np.ndarray | None, a_id: int | None, b_id: int | None, expected_choice: str | None) -> dict[str, Any]:
    a_logit, b_logit, margin = logit_margin(logits, a_id, b_id)
    expected_margin = None
    if margin is not None:
        expected_margin = margin if expected_choice == "A" else -margin
    return {
        "A_logit": a_logit,
        "B_logit": b_logit,
        "ab_margin": margin,
        "expected_choice": expected_choice,
        "expected_margin": expected_margin,
    }


def sample_diagnostic_records(records: list[dict[str, Any]], pair_labels: list[dict[str, Any]], config: dict[str, Any], max_samples: int | None) -> list[dict[str, Any]]:
    labels = {row["subset_id"]: row for row in pair_labels}
    include_groups = set(config.get("run", {}).get("include_behavior_groups", ["strict_correct", "one_side_correct", "both_wrong"]))
    enriched = []
    for row in records:
        label = labels.get(row.get("subset_id"))
        if not label or label.get("behavior_group") not in include_groups:
            continue
        enriched.append({**row, **label})
    target = max_samples or config.get("run", {}).get("debug_max_samples")
    if target:
        return deterministic_stratified_sample(
            enriched,
            int(target),
            int(config.get("seed", 42)),
            tuple(config.get("run", {}).get("stratify_by", ["source", "stress_type", "behavior_group"])),
        )
    return enriched


def extract_vectors_from_states(
    prompt_row: dict[str, Any],
    audit: dict[str, Any],
    states: Any,
    sites: list[str],
    vectors: list[np.ndarray],
    metadata: list[dict[str, Any]],
) -> None:
    for layer_id in states.layer_indices:
        array = states.get_layer(layer_id)
        for site in sites:
            vector = pool_site(array, site, audit)
            vectors.append(vector)
            metadata.append(
                {
                    "row_index": len(metadata),
                    "subset_id": prompt_row["subset_id"],
                    "source": prompt_row.get("source"),
                    "stress_type": prompt_row.get("stress_type"),
                    "behavior_group": prompt_row.get("behavior_group"),
                    "condition": prompt_row.get("condition"),
                    "prompt_variant": prompt_row.get("prompt_variant"),
                    "representation_site": site,
                    "layer_id": int(layer_id),
                    "vector_dim": int(vector.shape[-1]),
                }
            )


def extract_single_prompt_vectors(
    prompt_row: dict[str, Any],
    audit_by_key: dict[tuple[Any, Any, Any], dict[str, Any]],
    model: Any,
    sites: list[str],
    vectors: list[np.ndarray],
    metadata: list[dict[str, Any]],
) -> None:
    image = load_image(prompt_row["image_path"])
    states = model.extract_hidden_states(image, str(prompt_row["prompt_text"]))
    audit = audit_by_key[(prompt_row["subset_id"], prompt_row["prompt_variant"], prompt_row["condition"])]
    extract_vectors_from_states(prompt_row, audit, states, sites, vectors, metadata)


def extract_diagnostic_vectors(
    prompt_rows: list[dict[str, Any]],
    audit_rows: list[dict[str, Any]],
    model: Any | None,
    sites: list[str],
    args: argparse.Namespace,
    batch_size: int = 1,
) -> tuple[np.ndarray, list[dict[str, Any]], list[dict[str, Any]]]:
    if args.dry_run or model is None:
        return np.zeros((0, 0), dtype=np.float32), [], []
    audit_by_key = {
        (row["subset_id"], row["prompt_variant"], row["condition"]): row
        for row in audit_rows
    }
    vectors: list[np.ndarray] = []
    metadata: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    batch_size = max(1, int(batch_size or 1))
    progress = tqdm(
        total=len(prompt_rows),
        desc=f"E2.5 representation extraction bs={batch_size}",
        unit="prompt",
        disable=not progress_enabled(args),
    )
    for start in range(0, len(prompt_rows), batch_size):
        batch = prompt_rows[start : start + batch_size]
        try:
            images = [load_image(row["image_path"]) for row in batch]
            texts = [str(row["prompt_text"]) for row in batch]
            state_batch = model.extract_hidden_states_batch(images, texts)
            for prompt_row, states in zip(batch, state_batch, strict=True):
                audit = audit_by_key[(prompt_row["subset_id"], prompt_row["prompt_variant"], prompt_row["condition"])]
                extract_vectors_from_states(prompt_row, audit, states, sites, vectors, metadata)
        except Exception as batch_exc:
            # Some wrappers fall back poorly for particular image sizes/prompts.
            # Keep the diagnostic moving by isolating failures at per-prompt
            # granularity instead of dropping the whole batch.
            for prompt_row in batch:
                try:
                    extract_single_prompt_vectors(prompt_row, audit_by_key, model, sites, vectors, metadata)
                except Exception as exc:
                    failures.append(
                        {
                            "subset_id": prompt_row.get("subset_id"),
                            "prompt_variant": prompt_row.get("prompt_variant"),
                            "condition": prompt_row.get("condition"),
                            "error": str(exc),
                            "batch_error": str(batch_exc),
                        }
                    )
        finally:
            progress.update(len(batch))
    progress.close()
    if not vectors:
        return np.zeros((0, 0), dtype=np.float32), metadata, failures
    return np.vstack(vectors).astype(np.float32, copy=False), metadata, failures


def vector_lookup(vectors: np.ndarray, metadata: list[dict[str, Any]]) -> dict[tuple[str, str, str, int, str], np.ndarray]:
    lookup = {}
    for row in metadata:
        key = (row["subset_id"], row["prompt_variant"], row["representation_site"], int(row["layer_id"]), row["condition"])
        lookup[key] = np.asarray(vectors[int(row["row_index"])], dtype=np.float32)
    return lookup


def mean(values: Iterable[Any]) -> float | None:
    clean = [float(value) for value in values if value not in (None, "") and math.isfinite(float(value))]
    return float(np.mean(clean)) if clean else None


def compute_condition_distances(vectors: np.ndarray, metadata: list[dict[str, Any]]) -> list[dict[str, Any]]:
    lookup = vector_lookup(vectors, metadata)
    meta_by_id = {row["subset_id"]: row for row in metadata}
    keys = sorted({(row["subset_id"], row["prompt_variant"], row["representation_site"], int(row["layer_id"])) for row in metadata})
    rows = []
    for subset_id, variant, site, layer_id in keys:
        positive = lookup.get((subset_id, variant, site, layer_id, "positive"))
        preserve = lookup.get((subset_id, variant, site, layer_id, "preserve"))
        stress = lookup.get((subset_id, variant, site, layer_id, "stress"))
        if positive is None or preserve is None or stress is None:
            continue
        meta = meta_by_id[subset_id]
        cos_pp = cosine_distance(positive, preserve)
        cos_ps = cosine_distance(positive, stress)
        centered_pp = centered_cosine_distance(positive, preserve)
        centered_ps = centered_cosine_distance(positive, stress)
        l2_pp = l2_distance(positive, preserve)
        l2_ps = l2_distance(positive, stress)
        rows.append(
            {
                "subset_id": subset_id,
                "source": meta.get("source"),
                "stress_type": meta.get("stress_type"),
                "behavior_group": meta.get("behavior_group"),
                "prompt_variant": variant,
                "representation_site": site,
                "layer_id": layer_id,
                "cosine_distance_positive_preserve": cos_pp,
                "cosine_distance_positive_stress": cos_ps,
                "centered_cosine_distance_positive_preserve": centered_pp,
                "centered_cosine_distance_positive_stress": centered_ps,
                "l2_distance_positive_preserve": l2_pp,
                "l2_distance_positive_stress": l2_ps,
                "distance_gap": cos_ps - cos_pp,
                "centered_distance_gap": centered_ps - centered_pp,
                "l2_distance_gap": l2_ps - l2_pp,
            }
        )
    return rows


def rank_metrics(vectors: np.ndarray, metadata: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, int, str, str], list[int]] = defaultdict(list)
    for row in metadata:
        if row.get("condition") not in {"preserve", "stress"}:
            continue
        groups[(row["prompt_variant"], row["representation_site"], int(row["layer_id"]), row["condition"], row["behavior_group"])].append(int(row["row_index"]))
        groups[(row["prompt_variant"], row["representation_site"], int(row["layer_id"]), row["condition"], "all")].append(int(row["row_index"]))
    by_base: dict[tuple[str, str, int, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for (variant, site, layer_id, condition, group), indices in groups.items():
        metrics = compression_row(np.asarray(vectors[indices], dtype=np.float32))
        by_base[(variant, site, layer_id, group)][condition] = metrics
    rows = []
    for (variant, site, layer_id, group), values in sorted(by_base.items()):
        stress = values.get("stress")
        preserve = values.get("preserve")
        if not stress or not preserve:
            continue
        rows.append(
            {
                "prompt_variant": variant,
                "representation_site": site,
                "layer_id": layer_id,
                "behavior_group": group,
                "stress_pc1": stress["pc1_variance_ratio"],
                "preserve_pc1": preserve["pc1_variance_ratio"],
                "stress_pr": stress["participation_ratio"],
                "preserve_pr": preserve["participation_ratio"],
                "stress_effective_rank": stress["effective_rank"],
                "preserve_effective_rank": preserve["effective_rank"],
                "pc1_gap": stress["pc1_variance_ratio"] - preserve["pc1_variance_ratio"],
                "rank_drop": preserve["effective_rank"] - stress["effective_rank"],
            }
        )
    return rows


def aggregate_diagnostic_metrics(distance_rows: list[dict[str, Any]], rank_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rank_lookup = {(row["prompt_variant"], row["representation_site"], int(row["layer_id"]), row["behavior_group"]): row for row in rank_rows}
    groups: dict[tuple[str, str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in distance_rows:
        groups[(row["prompt_variant"], row["representation_site"], int(row["layer_id"]), row["behavior_group"])].append(row)
        groups[(row["prompt_variant"], row["representation_site"], int(row["layer_id"]), "all")].append(row)
    rows = []
    for (variant, site, layer_id, group), subset in sorted(groups.items()):
        rank = rank_lookup.get((variant, site, layer_id, group), {})
        rows.append(
            {
                "prompt_variant": variant,
                "representation_site": site,
                "layer_id": layer_id,
                "behavior_group": group,
                "n_samples": len(subset),
                "mean_cosine_distance_positive_preserve": mean(row["cosine_distance_positive_preserve"] for row in subset),
                "mean_cosine_distance_positive_stress": mean(row["cosine_distance_positive_stress"] for row in subset),
                "mean_distance_gap": mean(row["distance_gap"] for row in subset),
                "mean_centered_distance_gap": mean(row["centered_distance_gap"] for row in subset),
                "mean_l2_distance_gap": mean(row["l2_distance_gap"] for row in subset),
                **rank,
            }
        )
    return rows


def compute_logit_margins(prompt_rows: list[dict[str, Any]], model: Any | None, args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.dry_run or model is None or args.skip_generation:
        return []
    yes_id = token_id_for_label(model, "Yes")
    no_id = token_id_for_label(model, "No")
    a_id = token_id_for_label(model, "A")
    b_id = token_id_for_label(model, "B")
    rows = []
    for prompt_row in tqdm(prompt_rows, desc="E2.5 logit margins", unit="prompt", disable=not progress_enabled(args)):
        image = load_image(prompt_row["image_path"])
        logits = next_token_logits(model, image, str(prompt_row["prompt_text"]))
        base = {
            "subset_id": prompt_row["subset_id"],
            "source": prompt_row.get("source"),
            "stress_type": prompt_row.get("stress_type"),
            "behavior_group": prompt_row.get("behavior_group"),
            "prompt_variant": prompt_row.get("prompt_variant"),
            "condition": prompt_row.get("condition"),
        }
        if str(prompt_row.get("prompt_variant")) == "ab_pair_prompt":
            rows.append({**base, **ab_logit_margin(logits, a_id, b_id, prompt_row.get("expected_choice"))})
        else:
            rows.append({**base, **yes_no_logit_margin(logits, yes_id, no_id, str(prompt_row.get("condition")))})
    return rows


def logit_margin_summary(rows: list[dict[str, Any]]) -> dict[tuple[str, str], float]:
    groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        if row.get("expected_margin") is not None:
            groups[(row.get("prompt_variant"), row.get("behavior_group"))].append(float(row["expected_margin"]))
    return {key: mean(values) or 0.0 for key, values in groups.items()}


def rank_representations(metric_rows: list[dict[str, Any]], logit_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    logit_summary = logit_margin_summary(logit_rows)
    candidates = [row for row in metric_rows if row.get("behavior_group") == "strict_correct"]
    rows = []
    for row in candidates:
        scale = abs(float(row.get("mean_cosine_distance_positive_stress") or 0.0)) + abs(float(row.get("mean_l2_distance_gap") or 0.0))
        logit_score = logit_summary.get((row.get("prompt_variant"), "strict_correct"), 0.0)
        distance_gap = float(row.get("mean_distance_gap") or 0.0)
        centered_gap = float(row.get("mean_centered_distance_gap") or 0.0)
        l2_gap = float(row.get("mean_l2_distance_gap") or 0.0)
        pc1_gap = float(row.get("pc1_gap") or 0.0)
        rank_drop = float(row.get("rank_drop") or 0.0)
        directional_distance_gap = max(distance_gap, centered_gap, l2_gap, 0.0)
        directional_pc1_gap = max(pc1_gap, 0.0)
        directional_rank_drop = max(rank_drop, 0.0)
        has_desired_direction = (
            directional_distance_gap > 1e-5
            or directional_pc1_gap > 1e-3
            or directional_rank_drop > 0.05
            or logit_score > 0.0
        )
        score = (
            directional_distance_gap
            + directional_pc1_gap
            + directional_rank_drop * 0.01
            + (scale * 0.001 if has_desired_direction else 0.0)
            + max(logit_score, 0.0) * 0.001
        )
        rows.append(
            {
                "prompt_variant": row.get("prompt_variant"),
                "representation_site": row.get("representation_site"),
                "best_layer": row.get("layer_id"),
                "correct_only_distance_gap": distance_gap,
                "correct_only_centered_distance_gap": centered_gap,
                "correct_only_l2_distance_gap": l2_gap,
                "correct_only_pc1_gap": pc1_gap,
                "correct_only_rank_drop": rank_drop,
                "directional_distance_gap": directional_distance_gap,
                "directional_pc1_gap": directional_pc1_gap,
                "directional_rank_drop": directional_rank_drop,
                "logit_margin_separation": logit_score,
                "nonzero_distance_scale": scale,
                "has_desired_direction": has_desired_direction,
                "score": score,
            }
        )
    rows.sort(key=lambda row: float(row.get("score") or -math.inf), reverse=True)
    for index, row in enumerate(rows, start=1):
        row["rank"] = index
    return rows


def recommended_config(best: dict[str, Any] | None) -> dict[str, Any]:
    best = best or {}
    has_signal = bool(best.get("has_desired_direction"))
    return {
        "latent_prompt": {"prompt_variant": best.get("prompt_variant")},
        "latent_extraction": {
            "representation_site": best.get("representation_site") if has_signal else None,
            "pooling_method": best.get("representation_site") if has_signal else None,
            "preferred_layer": best.get("best_layer") if has_signal else None,
        },
        "latent_metrics": {
            "crash_metric": "correct_only_distance_gap",
            "include_logit_margins": bool(best.get("logit_margin_separation")) if has_signal else False,
            "distance_metric": "cosine" if has_signal else None,
        },
        "recommendation_status": "usable_signal_found" if has_signal else "no_task_aligned_signal_found",
    }


def write_recommended_config(path: Path, config_snippet: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config_snippet, sort_keys=False), encoding="utf-8")


def audit_warnings(audit_rows: list[dict[str, Any]]) -> list[str]:
    warnings = []
    if any(not row.get("caption_span_found") for row in audit_rows if row.get("prompt_variant") != "ab_pair_prompt"):
        warnings.append("caption_span could not be exactly located for some single-caption prompts")
    summary = prompt_token_audit_summary(audit_rows)
    identical_prompt = int(summary["positive_stress_prompt_identical_count"])
    identical_tokens = int(summary["positive_stress_token_identical_count"])
    if identical_prompt:
        warnings.append(f"positive/stress prompt hashes identical for {identical_prompt} prompt groups")
    if identical_tokens:
        warnings.append(f"positive/stress token ids identical for {identical_tokens} prompt groups")
    if any(not str(row.get("caption_text") or "").strip() for row in audit_rows):
        warnings.append("empty caption text detected")
    if any(not row.get("image_path") for row in audit_rows):
        warnings.append("missing image path detected")
    return warnings


def prompt_token_audit_summary(audit_rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_id_variant: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in audit_rows:
        by_id_variant[(row["subset_id"], row["prompt_variant"])].append(row)
    identical_prompt = 0
    identical_tokens = 0
    compared = 0
    for rows in by_id_variant.values():
        positive = next((row for row in rows if row["condition"] == "positive"), None)
        stress = next((row for row in rows if row["condition"] == "stress"), None)
        if positive and stress:
            compared += 1
            identical_prompt += int(positive["prompt_hash"] == stress["prompt_hash"])
            identical_tokens += int(positive["token_ids_hash"] == stress["token_ids_hash"])
    single_caption_rows = [row for row in audit_rows if row.get("prompt_variant") != "ab_pair_prompt"]
    return {
        "caption_span_found_rate": mean(1.0 if row.get("caption_span_found") else 0.0 for row in single_caption_rows),
        "positive_stress_prompt_groups_compared": compared,
        "positive_stress_prompt_identical_count": identical_prompt,
        "positive_stress_token_identical_count": identical_tokens,
        "prompt_hash_condition_mismatch_rate": None if compared == 0 else (compared - identical_prompt) / compared,
        "token_id_condition_mismatch_rate": None if compared == 0 else (compared - identical_tokens) / compared,
    }


def determine_status(ranking_rows: list[dict[str, Any]], warnings: list[str]) -> str:
    if any("prompt hashes identical" in warning or "token ids identical" in warning for warning in warnings):
        return "PASS_WITH_WARNINGS"
    if not ranking_rows:
        return "FAIL"
    best = ranking_rows[0]
    if best.get("has_desired_direction"):
        return "PASS_WITH_WARNINGS" if warnings else "PASS"
    return "FAIL"


def write_report(path: Path, config: dict[str, Any], sample_rows: list[dict[str, Any]], audit_rows: list[dict[str, Any]], metrics: list[dict[str, Any]], logit_rows: list[dict[str, Any]], ranking: list[dict[str, Any]], warnings: list[str]) -> None:
    best = ranking[0] if ranking else {}
    status = determine_status(ranking, warnings)
    counts = defaultdict(int)
    for row in sample_rows:
        counts[row.get("behavior_group")] += 1
    audit_summary = prompt_token_audit_summary(audit_rows)
    lines = [
        "# E2.5 Latent Signal Audit Report",
        "",
        "## Overview",
        "",
        "E2.5 was run because the initial E2 mean-text pooled signal was weak or inconclusive.",
        f"- model_alias: `{config.get('model', {}).get('model_alias')}`",
        f"- subset path: `{config.get('subset_path')}`",
        f"- E1 behavior path: `{config.get('e1_behavior_path')}`",
        f"- diagnostic samples: `{len(sample_rows)}`",
        f"- strict_correct / one_side_correct / both_wrong: `{counts['strict_correct']}` / `{counts['one_side_correct']}` / `{counts['both_wrong']}`",
        "",
        "## Prompt/Token Audit",
        "",
        f"- caption_span_found_rate: `{audit_summary['caption_span_found_rate']}`",
        f"- prompt_hash_condition_mismatch_rate: `{audit_summary['prompt_hash_condition_mismatch_rate']}`",
        f"- token_id_condition_mismatch_rate: `{audit_summary['token_id_condition_mismatch_rate']}`",
        f"- positive/stress prompt groups compared: `{audit_summary['positive_stress_prompt_groups_compared']}`",
        f"- audit rows: `{len(audit_rows)}`",
        "",
        "## Representation Site Comparison",
        "",
        "| rank | prompt_variant | representation_site | layer | distance_gap | pc1_gap | rank_drop | score |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in ranking[:15]:
        lines.append(
            f"| {row.get('rank')} | {row.get('prompt_variant')} | {row.get('representation_site')} | {row.get('best_layer')} | "
            f"{row.get('correct_only_distance_gap')} | {row.get('correct_only_pc1_gap')} | {row.get('correct_only_rank_drop')} | {row.get('score')} |"
        )
    lines.extend(
        [
            "",
            "## Logit-Margin Diagnostics",
            "",
            f"- logit rows: `{len(logit_rows)}`",
            "",
            "## Recommended E2 Rerun Configuration",
            "",
            f"- prompt_variant: `{best.get('prompt_variant')}`",
            f"- representation_site: `{best.get('representation_site')}`",
            f"- best_layer: `{best.get('best_layer')}`",
            "",
            "## Decision",
            "",
            f"Status: `{status}`",
            "",
            "## Warnings",
            "",
        ]
    )
    lines.extend(f"- {warning}" for warning in warnings) if warnings else lines.append("- none")
    lines.extend(
        [
            "",
            "## Recommended Next Step",
            "",
            "Rerun E2 with `recommended_e2_rerun_config.yaml` if status is PASS or PASS_WITH_WARNINGS.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_plots(output_dir: Path, metrics: list[dict[str, Any]], logit_rows: list[dict[str, Any]], ranking: list[dict[str, Any]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    top = [row for row in ranking[:20]]
    if top:
        labels = [f"{row['prompt_variant']}\n{row['representation_site']}" for row in top]
        plt.figure(figsize=(10, 5))
        plt.bar(range(len(top)), [row.get("correct_only_distance_gap") or 0 for row in top])
        plt.xticks(range(len(top)), labels, rotation=90)
        plt.tight_layout()
        plt.savefig(plot_dir / "distance_gap_by_representation_site.png", dpi=160)
        plt.close()
        plt.figure(figsize=(10, 5))
        plt.bar(range(len(top)), [row.get("correct_only_pc1_gap") or 0 for row in top])
        plt.xticks(range(len(top)), labels, rotation=90)
        plt.tight_layout()
        plt.savefig(plot_dir / "pc1_gap_by_site.png", dpi=160)
        plt.close()
    if logit_rows:
        groups = defaultdict(list)
        for row in logit_rows:
            if row.get("expected_margin") is not None:
                groups[str(row.get("condition"))].append(float(row["expected_margin"]))
        plt.figure(figsize=(7, 4))
        plt.bar(list(groups), [mean(values) or 0 for values in groups.values()])
        plt.tight_layout()
        plt.savefig(plot_dir / "logit_margin_by_condition.png", dpi=160)
        plt.close()
    if ranking:
        best = ranking[0]
        rows = [
            row for row in metrics
            if row.get("prompt_variant") == best.get("prompt_variant")
            and row.get("representation_site") == best.get("representation_site")
            and row.get("behavior_group") == "strict_correct"
        ]
        rows = sorted(rows, key=lambda row: int(row["layer_id"]))
        plt.figure(figsize=(7, 4))
        plt.plot([row["layer_id"] for row in rows], [row.get("mean_distance_gap") or 0 for row in rows])
        plt.tight_layout()
        plt.savefig(plot_dir / "layerwise_distance_gap_best_site.png", dpi=160)
        plt.close()


def load_records(config: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    records = load_jsonl(Path(config["subset_path"]))
    records = attach_resolved_image_paths(records, config)
    behavior_rows = load_jsonl(Path(config["e1_behavior_path"]))
    validate_subset_behavior_alignment(records, behavior_rows, True)
    return records, behavior_rows


def run_metadata(config_path: Path, config: dict[str, Any], sample_rows: list[dict[str, Any]], paths: dict[str, Path]) -> dict[str, Any]:
    return {
        "timestamp_utc": __import__("datetime").datetime.utcnow().isoformat() + "Z",
        "git_commit": git_commit_hash(),
        "config_path": str(config_path),
        "resolved_config": config,
        "sample_count": len(sample_rows),
        "output_paths": {key: str(path) for key, path in paths.items()},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--debug-max-samples", type=int)
    parser.add_argument("--batch-size", type=int, help="Batch size for hidden-state extraction.")
    parser.add_argument("--prompt-variant")
    parser.add_argument("--representation-site")
    parser.add_argument("--skip-generation", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config)
    config = read_config(config_path)
    output_dir = Path(config.get("output_dir", "outputs/s3e/e25_latent_signal_audit/qwen3vl_4b"))
    config["output_dir"] = str(output_dir)
    paths = output_paths(output_dir, as_bool(config.get("reports", {}).get("write_plots", True)))
    ensure_writable(paths, args.overwrite or as_bool(config.get("overwrite", False)), args.dry_run)
    records, behavior_rows = load_records(config)
    pair_labels = create_behavior_pair_labels(behavior_rows)
    sample_rows = sample_diagnostic_records(records, pair_labels, config, args.debug_max_samples)
    prompt_rows = build_prompt_records(sample_rows, config, args.prompt_variant)
    if args.representation_site:
        sites = [args.representation_site]
    else:
        sites = list(config.get("representation_sites", ["mean_text_tokens"]))

    model = None
    if not args.dry_run:
        model = resolve_model(config, argparse.Namespace(model_alias=config.get("model", {}).get("model_alias")))
        model.load()
    audit_rows = audit_prompt_tokens(prompt_rows, model)
    warnings = audit_warnings(audit_rows)
    batch_size = args.batch_size or int(config.get("run", {}).get("batch_size", 1))
    vectors, vector_metadata, failures = extract_diagnostic_vectors(
        prompt_rows,
        audit_rows,
        model,
        sites,
        args,
        batch_size=batch_size,
    )
    logit_rows = compute_logit_margins(prompt_rows, model, args)
    distance_rows = compute_condition_distances(vectors, vector_metadata) if len(vector_metadata) else []
    rank_rows = rank_metrics(vectors, vector_metadata) if len(vector_metadata) else []
    metric_rows = aggregate_diagnostic_metrics(distance_rows, rank_rows)
    ranking = rank_representations(metric_rows, logit_rows)
    recommended = recommended_config(ranking[0] if ranking else None)

    if not args.dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)
        write_csv(paths["prompt_token_audit"], audit_rows, AUDIT_FIELDS)
        write_csv(paths["diagnostic_latent_metrics"], metric_rows)
        write_csv(paths["logit_margin_diagnostics"], logit_rows)
        write_csv(paths["representation_site_ranking"], ranking)
        write_recommended_config(paths["recommended_config"], recommended)
        paths["vectors"].parent.mkdir(parents=True, exist_ok=True)
        np.save(paths["vectors"], vectors.astype(np.float32, copy=False))
        write_jsonl(paths["vector_metadata"], vector_metadata)
        if as_bool(config.get("reports", {}).get("write_plots", True)):
            write_plots(output_dir, metric_rows, logit_rows, ranking)
        write_report(paths["report"], config, sample_rows, audit_rows, metric_rows, logit_rows, ranking, warnings + [f"extraction failures: {len(failures)}"] if failures else warnings)
        write_json(paths["metadata"], run_metadata(config_path, config, sample_rows, paths))

    best = ranking[0] if ranking else {}
    counts = defaultdict(int)
    for row in sample_rows:
        counts[row.get("behavior_group")] += 1
    audit_summary = prompt_token_audit_summary(audit_rows)
    status = determine_status(ranking, warnings)
    print("E2.5 Latent Signal Audit completed.")
    print("")
    print("Model:")
    print(config.get("model", {}).get("model_alias"))
    print("")
    print("Samples:")
    print(f"- total diagnostic samples: {len(sample_rows)}")
    print(f"- strict_correct: {counts['strict_correct']}")
    print(f"- one_side_correct: {counts['one_side_correct']}")
    print(f"- both_wrong: {counts['both_wrong']}")
    print("")
    print("Prompt/token audit:")
    print(f"- caption_span_found_rate: {audit_summary['caption_span_found_rate']}")
    print(f"- prompt_hash_condition_mismatch_rate: {audit_summary['prompt_hash_condition_mismatch_rate']}")
    print(f"- token_id_condition_mismatch_rate: {audit_summary['token_id_condition_mismatch_rate']}")
    print("")
    print("Best representation site:")
    print(f"- prompt_variant: {best.get('prompt_variant')}")
    print(f"- representation_site: {best.get('representation_site')}")
    print(f"- best_layer: {best.get('best_layer')}")
    print(f"- correct_only_distance_gap: {best.get('correct_only_distance_gap')}")
    print(f"- correct_only_pc1_gap: {best.get('correct_only_pc1_gap')}")
    print(f"- correct_only_rank_drop: {best.get('correct_only_rank_drop')}")
    print(f"- logit_margin_separation: {best.get('logit_margin_separation')}")
    print("")
    print("Status:")
    print(status)
    print("")
    print("Recommended next step:")
    print("Rerun E2 with recommended_e2_rerun_config.yaml if PASS or PASS_WITH_WARNINGS.")


if __name__ == "__main__":
    main()
