#!/usr/bin/env python3
"""Run E1: S3E behavior baseline on the fixed stratified subset.

E1 establishes the behavior-side substrate for later S3E latent and
intervention analyses. It operates only on the fixed stratified semantic stress
subset and intentionally does not introduce stress severity labels.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from run_s3e_sanity_checks import (  # noqa: E402
    as_bool,
    attach_resolved_image_paths,
    build_choice_prompt,
    deterministic_stratified_sample,
    ensure_writable,
    load_image,
    load_jsonl,
    parse_ab_choice,
    parse_prediction_result,
    rate,
    read_config,
    resolve_model,
    run_model_preflight,
    write_csv,
    write_jsonl,
)


VALID_ADAPTER_TYPES = {"generative_mllm", "contrastive_clip", "blip_itm"}
GEN_STRESS_CONDITIONS = {
    "positive_vs_stress_original",
    "positive_vs_stress_swapped",
    "positive_vs_random_negative",
}
METRIC_COLUMNS = [
    "model_alias",
    "adapter_type",
    "scope",
    "source",
    "stress_type",
    "n_rows",
    "evaluated_samples",
    "original_accuracy",
    "swapped_accuracy",
    "original_valid_only_accuracy",
    "swapped_valid_only_accuracy",
    "avg_pair_accuracy",
    "strict_swap_robust_accuracy",
    "swap_consistency_rate",
    "invalid_rate",
    "parse_failure_rate",
    "A_preference_rate",
    "B_preference_rate",
    "ab_accuracy_gap",
    "accuracy",
    "valid_score_count",
    "score_nan_rate",
    "score_inf_rate",
    "mean_pos_stress_margin",
    "median_pos_stress_margin",
    "margin_std",
    "positive_score_mean",
    "stress_score_mean",
    "preserve_available_count",
    "preserve_A_preference_rate",
    "preserve_B_preference_rate",
    "preserve_invalid_rate",
    "preserve_original_wording_preference",
    "preserve_rewrite_preference",
    "preserve_closer_than_stress_rate",
    "warnings",
    "status",
]


def progress_enabled(args: argparse.Namespace) -> bool:
    return not getattr(args, "dry_run", False) and not getattr(args, "no_progress", False) and sys.stderr.isatty()


@dataclass
class ModelRunResult:
    model_alias: str
    adapter_type: str
    status: str
    raw_rows: list[dict[str, Any]] = field(default_factory=list)
    normalized_rows: list[dict[str, Any]] = field(default_factory=list)
    overall_rows: list[dict[str, Any]] = field(default_factory=list)
    by_source_rows: list[dict[str, Any]] = field(default_factory=list)
    by_stress_rows: list[dict[str, Any]] = field(default_factory=list)
    by_source_stress_rows: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    skipped_samples: int = 0


def canonical_model_alias(alias: str) -> str:
    """Map E1 paper-facing aliases to local model-registry aliases."""
    normalized = alias.strip()
    mapping = {
        "qwen3vl_4b": "qwen3-vl-4b",
        "qwen3vl_8b": "qwen3-vl-8b",
        "qwen3vl_32b": "qwen3-vl-32b",
        "gemma3_4b": "gemma3-4b",
        "gemma3_27b": "gemma3-27b",
        "internvl3_8b": "internvl3-8b",
        "internvl3_38b": "internvl3-38b",
    }
    return mapping.get(normalized, normalized)


def parse_enabled_models(value: str | None) -> set[str] | None:
    if not value:
        return None
    return {item.strip() for item in value.split(",") if item.strip()}


def select_model_configs(config: dict[str, Any], args: argparse.Namespace) -> list[dict[str, Any]]:
    enabled_arg = parse_enabled_models(args.enabled_models)
    requested_aliases = set(args.model_alias or [])
    selected: list[dict[str, Any]] = []
    for model_cfg in config.get("models", []):
        model_cfg = dict(model_cfg)
        alias = str(model_cfg.get("model_alias") or "")
        adapter_type = str(model_cfg.get("adapter_type") or "")
        if adapter_type not in VALID_ADAPTER_TYPES:
            raise ValueError(f"Unknown adapter_type for {alias}: {adapter_type}")
        if enabled_arg is not None and alias not in enabled_arg:
            continue
        elif enabled_arg is None and requested_aliases and alias not in requested_aliases:
            continue
        elif enabled_arg is None and not requested_aliases and not as_bool(model_cfg.get("enabled", False)):
            continue
        if args.adapter_type and adapter_type != args.adapter_type:
            continue
        selected.append(model_cfg)
    if not selected:
        raise ValueError("No E1 models selected. Enable a model or pass --model-alias/--enabled-models.")
    return selected


def validate_subset_records(records: list[dict[str, Any]]) -> None:
    errors: list[str] = []
    seen: set[str] = set()
    for index, row in enumerate(records, start=1):
        sid = str(row.get("subset_id") or "")
        if not sid:
            errors.append(f"row {index}: missing subset_id")
        elif sid in seen:
            errors.append(f"{sid}: duplicate subset_id")
        seen.add(sid)
        if not str(row.get("positive_caption") or "").strip():
            errors.append(f"{sid or index}: missing positive_caption")
        if not str(row.get("stress_caption") or "").strip():
            errors.append(f"{sid or index}: missing stress_caption")
        image_path = str(row.get("image_path") or "").strip()
        if not image_path:
            errors.append(f"{sid or index}: missing image_path")
        elif not Path(image_path).exists():
            errors.append(f"{sid or index}: image_path does not exist: {image_path}")
    if errors:
        preview = "\n".join(errors[:20])
        suffix = f"\n... {len(errors) - 20} more" if len(errors) > 20 else ""
        raise ValueError(f"E1 subset validation failed:\n{preview}{suffix}")


def choose_records(records: list[dict[str, Any]], config: dict[str, Any], args: argparse.Namespace) -> list[dict[str, Any]]:
    run_cfg = config.get("run", {}) or {}
    debug_max = args.debug_max_samples
    if debug_max is None and run_cfg.get("debug_max_samples") is not None:
        debug_max = int(run_cfg["debug_max_samples"])
    if debug_max:
        return deterministic_stratified_sample(records, int(debug_max), int(config.get("seed", 42)))
    return list(records)


def build_generative_request(
    sample: dict[str, Any],
    condition_name: str,
    prompt_version: str = "v1",
) -> dict[str, Any] | None:
    positive = str(sample.get("positive_caption") or "")
    stress = str(sample.get("stress_caption") or "")
    preserve = sample.get("preserve_caption")
    random_negative = sample.get("random_negative_caption")

    if condition_name == "positive_vs_stress_original":
        caption_a, caption_b = positive, stress
        label_a, label_b = "positive", "stress"
        expected_choice = "A"
        expected_semantic_label = "positive"
    elif condition_name == "positive_vs_stress_swapped":
        caption_a, caption_b = stress, positive
        label_a, label_b = "stress", "positive"
        expected_choice = "B"
        expected_semantic_label = "positive"
    elif condition_name == "positive_vs_preserve":
        if not preserve:
            return None
        caption_a, caption_b = positive, str(preserve)
        label_a, label_b = "positive", "preserve"
        expected_choice = None
        expected_semantic_label = None
    elif condition_name == "positive_vs_random_negative":
        if not random_negative:
            return None
        caption_a, caption_b = positive, str(random_negative)
        label_a, label_b = "positive", "random_negative"
        expected_choice = "A"
        expected_semantic_label = "positive"
    else:
        raise ValueError(f"Unknown E1 generative condition: {condition_name}")

    return {
        "subset_id": sample["subset_id"],
        "original_sample_id": sample.get("original_sample_id"),
        "source": sample.get("source"),
        "stress_type": sample.get("stress_type"),
        "image_id": sample.get("image_id"),
        "image_path": sample.get("image_path"),
        "condition_name": condition_name,
        "caption_A": caption_a,
        "caption_B": caption_b,
        "semantic_label_A": label_a,
        "semantic_label_B": label_b,
        "expected_choice": expected_choice,
        "expected_semantic_label": expected_semantic_label,
        "prompt": build_choice_prompt(caption_a, caption_b),
        "prompt_version": prompt_version,
        "positive_caption": positive,
        "stress_caption": stress,
        "preserve_caption": preserve,
        "random_negative_caption": random_negative,
        "metadata": sample.get("metadata") or {},
    }


def predicted_label_from_choice(row: dict[str, Any], parsed_choice: str | None) -> str | None:
    if parsed_choice == "A":
        return row.get("semantic_label_A")
    if parsed_choice == "B":
        return row.get("semantic_label_B")
    return None


def raw_to_normalized(row: dict[str, Any]) -> dict[str, Any]:
    normalized = {
        "subset_id": row.get("subset_id"),
        "original_sample_id": row.get("original_sample_id"),
        "source": row.get("source"),
        "stress_type": row.get("stress_type"),
        "image_id": row.get("image_id"),
        "image_path": row.get("image_path"),
        "model_alias": row.get("model_alias"),
        "adapter_type": row.get("adapter_type"),
        "condition_name": row.get("condition_name"),
        "behavior_protocol": row.get("behavior_protocol"),
        "positive_caption": row.get("positive_caption"),
        "stress_caption": row.get("stress_caption"),
        "preserve_caption": row.get("preserve_caption"),
        "predicted_semantic_label": row.get("predicted_semantic_label"),
        "is_correct": row.get("is_correct"),
        "valid_result": row.get("valid_result"),
        "raw_output": row.get("raw_output"),
        "parsed_choice": row.get("parsed_choice"),
        "parse_status": row.get("parse_status"),
        "score_positive": row.get("score_positive"),
        "score_stress": row.get("score_stress"),
        "score_preserve": row.get("score_preserve"),
        "margin_pos_stress": row.get("margin_pos_stress"),
        "metadata": row.get("metadata") or {},
    }
    return normalized


def generative_condition_names(config: dict[str, Any], args: argparse.Namespace) -> list[str]:
    cfg = config.get("behavior_conditions", {}).get("generative_mllm", {}) or {}
    names: list[str] = []
    if as_bool(cfg.get("run_positive_vs_stress_original", True)):
        names.append("positive_vs_stress_original")
    if as_bool(cfg.get("run_positive_vs_stress_swapped", True)) and not args.skip_swapped:
        names.append("positive_vs_stress_swapped")
    if as_bool(cfg.get("run_positive_vs_preserve", True)) and not args.skip_preserve:
        names.append("positive_vs_preserve")
    if as_bool(cfg.get("run_positive_vs_random_negative", False)):
        names.append("positive_vs_random_negative")
    return names


def resolve_generative_model(model_cfg: dict[str, Any]) -> Any:
    alias = canonical_model_alias(str(model_cfg.get("model_alias") or ""))
    model_id = model_cfg.get("model_name_or_path")
    family = str(model_cfg.get("model_family") or alias.rsplit("-", 1)[0] or "qwen3-vl").replace("_", "-")
    return resolve_model(
        {
            **model_cfg,
            "anchor_model_tag": alias,
            "model_name": alias,
            "model_name_or_path": model_id,
            "model_family": family,
        }
    )


def run_generative_model(
    records: list[dict[str, Any]],
    model_cfg: dict[str, Any],
    config: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    alias = str(model_cfg["model_alias"])
    model = resolve_generative_model(model_cfg)
    if not args.dry_run:
        preflight = run_model_preflight(model, Path(config["output_dir"]) / alias, dry_run=False)
        if preflight.get("status") == "FAIL":
            raise RuntimeError(f"Model preflight failed for {alias}: {preflight.get('error')}")
    else:
        model.load()

    cfg = config.get("behavior_conditions", {}).get("generative_mllm", {}) or {}
    prompt_version = str(cfg.get("prompt_version", "v1"))
    condition_names = generative_condition_names(config, args)
    raw_rows: list[dict[str, Any]] = []
    normalized_rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    preserve_missing = 0
    random_missing = 0

    total = len(records) * len(condition_names)
    progress = tqdm(
        total=total,
        desc=f"E1 {alias} generative",
        unit="prompt",
        disable=not progress_enabled(args),
    )
    try:
        for sample in records:
            for condition_name in condition_names:
                request = build_generative_request(sample, condition_name, prompt_version)
                if request is None:
                    if condition_name == "positive_vs_preserve":
                        preserve_missing += 1
                    elif condition_name == "positive_vs_random_negative":
                        random_missing += 1
                    progress.update(1)
                    continue
                raw_output = ""
                parsed = {"parsed_choice": None, "parse_status": "invalid", "parse_reason": "not_run"}
                execution_status = "not_run"
                execution_error = ""
                try:
                    image = load_image(request["image_path"])
                    result = model.predict(image, request["caption_A"], request["caption_B"])
                    raw_output, parsed = parse_prediction_result(result)
                    execution_status = "ok"
                except Exception as exc:
                    raw_output = f"ERROR: {exc}"
                    parsed = {"parsed_choice": None, "parse_status": "invalid", "parse_reason": "model_error"}
                    execution_status = "failed"
                    execution_error = str(exc)

                predicted = predicted_label_from_choice(request, parsed.get("parsed_choice"))
                is_correct = None
                if request.get("expected_semantic_label") is not None:
                    is_correct = predicted == request["expected_semantic_label"]
                row = {
                    **request,
                    "model_alias": alias,
                    "adapter_type": "generative_mllm",
                    "behavior_protocol": "generative_ab",
                    "raw_output": raw_output,
                    "parsed_choice": parsed.get("parsed_choice"),
                    "parse_status": parsed.get("parse_status"),
                    "parse_reason": parsed.get("parse_reason"),
                    "predicted_semantic_label": predicted,
                    "is_correct": is_correct,
                    "valid_result": execution_status == "ok" and parsed.get("parse_status") == "valid",
                    "execution_status": execution_status,
                    "execution_error": execution_error,
                }
                raw_rows.append(row)
                normalized_rows.append(raw_to_normalized(row))
                progress.update(1)
    finally:
        progress.close()
    if preserve_missing:
        warnings.append(f"positive_vs_preserve skipped for {preserve_missing} records without preserve_caption")
    if random_missing:
        warnings.append(f"positive_vs_random_negative skipped for {random_missing} records without random_negative_caption")
    return raw_rows, normalized_rows, warnings


class ClipScoringAdapter:
    """Small CLIP scoring adapter used when contrastive_clip is enabled."""

    def __init__(self, model_id: str | None, device: str, dtype: str) -> None:
        self.model_id = model_id or "openai/clip-vit-large-patch14"
        self.device = device
        self.dtype = dtype
        self._model = None
        self._processor = None

    def load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import CLIPModel, CLIPProcessor

        dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
        torch_dtype = dtype_map.get(self.dtype, None)
        self._processor = CLIPProcessor.from_pretrained(self.model_id)
        self._model = CLIPModel.from_pretrained(self.model_id, torch_dtype=torch_dtype)
        target = "cuda" if self.device == "cuda" and torch.cuda.is_available() else self.device
        self._model.to(target)
        self._model.eval()

    def score(self, image_path: str, caption: str) -> float:
        import torch

        self.load()
        image = load_image(image_path)
        inputs = self._processor(text=[caption], images=image, return_tensors="pt", padding=True)
        inputs = {k: v.to(self._model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self._model(**inputs)
        return float(outputs.logits_per_image[0, 0].item())


class BlipItmAdapter:
    """BLIP ITM scoring adapter used when blip_itm is enabled."""

    def __init__(self, model_id: str | None, device: str, dtype: str) -> None:
        self.model_id = model_id or "Salesforce/blip-itm-base-coco"
        self.device = device
        self.dtype = dtype
        self._model = None
        self._processor = None

    def load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import BlipForImageTextRetrieval, BlipProcessor

        dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
        torch_dtype = dtype_map.get(self.dtype, None)
        self._processor = BlipProcessor.from_pretrained(self.model_id)
        self._model = BlipForImageTextRetrieval.from_pretrained(self.model_id, torch_dtype=torch_dtype)
        target = "cuda" if self.device == "cuda" and torch.cuda.is_available() else self.device
        self._model.to(target)
        self._model.eval()

    def score(self, image_path: str, caption: str) -> float:
        import torch

        self.load()
        image = load_image(image_path)
        inputs = self._processor(images=image, text=caption, return_tensors="pt")
        inputs = {k: v.to(self._model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self._model(**inputs)
        logits = getattr(outputs, "itm_score", None)
        if logits is None:
            logits = outputs.logits_per_image
        return float(logits.reshape(-1)[-1].item())


def score_is_invalid(value: Any) -> bool:
    try:
        return math.isnan(float(value)) or math.isinf(float(value))
    except (TypeError, ValueError):
        return True


def run_scoring_model(
    records: list[dict[str, Any]],
    model_cfg: dict[str, Any],
    config: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    alias = str(model_cfg["model_alias"])
    adapter_type = str(model_cfg["adapter_type"])
    if adapter_type == "contrastive_clip":
        adapter = ClipScoringAdapter(model_cfg.get("model_name_or_path"), model_cfg.get("device", "cuda"), model_cfg.get("dtype", "float16"))
        protocol = "contrastive_similarity"
    elif adapter_type == "blip_itm":
        adapter = BlipItmAdapter(model_cfg.get("model_name_or_path"), model_cfg.get("device", "cuda"), model_cfg.get("dtype", "float16"))
        protocol = "blip_itm"
    else:
        raise ValueError(f"Unsupported scoring adapter: {adapter_type}")
    if not args.dry_run:
        adapter.load()

    cond_cfg = config.get("behavior_conditions", {}).get(adapter_type, {}) or {}
    run_preserve = as_bool(cond_cfg.get("run_positive_vs_preserve", True)) and not args.skip_preserve
    run_random = as_bool(cond_cfg.get("run_positive_vs_random_negative", False))
    raw_rows: list[dict[str, Any]] = []
    normalized_rows: list[dict[str, Any]] = []
    warnings: list[str] = []

    for sample in tqdm(
        records,
        desc=f"E1 {alias} scoring",
        unit="sample",
        disable=not progress_enabled(args),
    ):
        row = {
            "subset_id": sample.get("subset_id"),
            "original_sample_id": sample.get("original_sample_id"),
            "source": sample.get("source"),
            "stress_type": sample.get("stress_type"),
            "image_id": sample.get("image_id"),
            "image_path": sample.get("image_path"),
            "model_alias": alias,
            "adapter_type": adapter_type,
            "condition_name": "positive_vs_stress",
            "behavior_protocol": protocol,
            "positive_caption": sample.get("positive_caption"),
            "stress_caption": sample.get("stress_caption"),
            "preserve_caption": sample.get("preserve_caption"),
            "metadata": sample.get("metadata") or {},
            "execution_status": "not_run",
            "execution_error": "",
        }
        try:
            score_positive = adapter.score(str(sample["image_path"]), str(sample["positive_caption"]))
            score_stress = adapter.score(str(sample["image_path"]), str(sample["stress_caption"]))
            score_preserve = None
            score_random = None
            if run_preserve and sample.get("preserve_caption"):
                score_preserve = adapter.score(str(sample["image_path"]), str(sample["preserve_caption"]))
            if run_random and sample.get("random_negative_caption"):
                score_random = adapter.score(str(sample["image_path"]), str(sample["random_negative_caption"]))
            predicted = "positive" if score_positive > score_stress else "stress"
            row.update(
                {
                    "score_positive": score_positive,
                    "score_stress": score_stress,
                    "score_preserve": score_preserve,
                    "score_random_negative": score_random,
                    "margin_pos_stress": score_positive - score_stress,
                    "pos_preserve_margin": None if score_preserve is None else score_positive - score_preserve,
                    "stress_preserve_margin": None if score_preserve is None else score_preserve - score_stress,
                    "predicted_semantic_label": predicted,
                    "is_correct": predicted == "positive",
                    "valid_result": not score_is_invalid(score_positive) and not score_is_invalid(score_stress),
                    "execution_status": "ok",
                }
            )
        except Exception as exc:
            row.update(
                {
                    "score_positive": None,
                    "score_stress": None,
                    "score_preserve": None,
                    "score_random_negative": None,
                    "margin_pos_stress": None,
                    "predicted_semantic_label": None,
                    "is_correct": None,
                    "valid_result": False,
                    "execution_status": "failed",
                    "execution_error": str(exc),
                }
            )
        raw_rows.append(row)
        normalized_rows.append(raw_to_normalized(row))
    return raw_rows, normalized_rows, warnings


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def std(values: list[float]) -> float | None:
    return statistics.pstdev(values) if len(values) > 1 else (0.0 if values else None)


def bool_score(value: Any, invalid_counts_as_incorrect: bool = True) -> float | None:
    if value is True:
        return 1.0
    if value is False or invalid_counts_as_incorrect:
        return 0.0
    return None


def summarize_generative_rows(
    rows: list[dict[str, Any]],
    model_alias: str,
    adapter_type: str,
    warnings_cfg: dict[str, Any],
    invalid_counts_as_incorrect: bool,
) -> dict[str, Any]:
    stress_rows = [row for row in rows if row.get("condition_name") in {"positive_vs_stress_original", "positive_vs_stress_swapped"}]
    original = [row for row in rows if row.get("condition_name") == "positive_vs_stress_original"]
    swapped = [row for row in rows if row.get("condition_name") == "positive_vs_stress_swapped"]
    valid_stress = [row for row in stress_rows if row.get("parse_status") == "valid" and row.get("execution_status") == "ok"]
    original_valid = [row for row in original if row.get("parse_status") == "valid" and row.get("execution_status") == "ok"]
    swapped_valid = [row for row in swapped if row.get("parse_status") == "valid" and row.get("execution_status") == "ok"]
    original_scores = [bool_score(row.get("is_correct"), invalid_counts_as_incorrect) for row in original]
    swapped_scores = [bool_score(row.get("is_correct"), invalid_counts_as_incorrect) for row in swapped]
    original_scores = [value for value in original_scores if value is not None]
    swapped_scores = [value for value in swapped_scores if value is not None]

    original_by_id = {row["subset_id"]: row for row in original}
    swapped_by_id = {row["subset_id"]: row for row in swapped}
    pair_ids = sorted(set(original_by_id) & set(swapped_by_id))
    pair_avg_values: list[float] = []
    pair_strict_values: list[float] = []
    consistency_values: list[float] = []
    for sid in pair_ids:
        left = original_by_id[sid]
        right = swapped_by_id[sid]
        left_correct = bool_score(left.get("is_correct"), True) or 0.0
        right_correct = bool_score(right.get("is_correct"), True) or 0.0
        pair_avg_values.append((left_correct + right_correct) / 2.0)
        pair_strict_values.append(1.0 if left_correct == 1.0 and right_correct == 1.0 else 0.0)
        if left.get("predicted_semantic_label") and right.get("predicted_semantic_label"):
            consistency_values.append(1.0 if left["predicted_semantic_label"] == right["predicted_semantic_label"] else 0.0)

    preserve = [row for row in rows if row.get("condition_name") == "positive_vs_preserve"]
    preserve_valid = [row for row in preserve if row.get("parse_status") == "valid" and row.get("execution_status") == "ok"]
    original_accuracy = mean(original_scores)
    swapped_accuracy = mean(swapped_scores)
    warnings: list[str] = []
    invalid_rate = rate([row for row in stress_rows if row.get("execution_status") == "ok"], lambda row: row.get("parse_status") != "valid")
    a_rate = rate(valid_stress, lambda row: row.get("parsed_choice") == "A")
    b_rate = rate(valid_stress, lambda row: row.get("parsed_choice") == "B")
    ab_gap = None if original_accuracy is None or swapped_accuracy is None else abs(original_accuracy - swapped_accuracy)
    if invalid_rate is not None and invalid_rate > float(warnings_cfg.get("max_invalid_rate", 0.10)):
        warnings.append(f"invalid_rate {invalid_rate:.3f} exceeds threshold")
    if ab_gap is not None and ab_gap > float(warnings_cfg.get("max_ab_accuracy_gap", 0.10)):
        warnings.append(f"ab_accuracy_gap {ab_gap:.3f} exceeds threshold")
    if max(a_rate or 0.0, b_rate or 0.0) > float(warnings_cfg.get("max_extreme_position_bias", 0.75)):
        warnings.append("A/B preference rate is extreme")
    if not swapped:
        warnings.append("swapped condition is missing")

    return {
        "model_alias": model_alias,
        "adapter_type": adapter_type,
        "n_rows": len(rows),
        "evaluated_samples": len({row.get("subset_id") for row in stress_rows}),
        "original_accuracy": original_accuracy,
        "swapped_accuracy": swapped_accuracy,
        "original_valid_only_accuracy": rate(original_valid, lambda row: row.get("is_correct") is True),
        "swapped_valid_only_accuracy": rate(swapped_valid, lambda row: row.get("is_correct") is True),
        "original_invalid_rate": rate([row for row in original if row.get("execution_status") == "ok"], lambda row: row.get("parse_status") != "valid"),
        "swapped_invalid_rate": rate([row for row in swapped if row.get("execution_status") == "ok"], lambda row: row.get("parse_status") != "valid"),
        "avg_pair_accuracy": mean(pair_avg_values),
        "strict_swap_robust_accuracy": mean(pair_strict_values),
        "swap_consistency_rate": mean(consistency_values),
        "semantic_positive_choice_rate": rate(valid_stress, lambda row: row.get("predicted_semantic_label") == "positive"),
        "semantic_stress_choice_rate": rate(valid_stress, lambda row: row.get("predicted_semantic_label") == "stress"),
        "invalid_rate": invalid_rate,
        "parse_failure_rate": invalid_rate,
        "A_preference_rate": a_rate,
        "B_preference_rate": b_rate,
        "ab_accuracy_gap": ab_gap,
        "preserve_available_count": len(preserve),
        "preserve_A_preference_rate": rate(preserve_valid, lambda row: row.get("parsed_choice") == "A"),
        "preserve_B_preference_rate": rate(preserve_valid, lambda row: row.get("parsed_choice") == "B"),
        "preserve_invalid_rate": rate([row for row in preserve if row.get("execution_status") == "ok"], lambda row: row.get("parse_status") != "valid"),
        "preserve_original_wording_preference": rate(preserve_valid, lambda row: row.get("predicted_semantic_label") == "positive"),
        "preserve_rewrite_preference": rate(preserve_valid, lambda row: row.get("predicted_semantic_label") == "preserve"),
        "warnings": "; ".join(warnings),
        "status": "PASS_WITH_WARNINGS" if warnings else "PASS",
    }


def summarize_scoring_rows(rows: list[dict[str, Any]], model_alias: str, adapter_type: str) -> dict[str, Any]:
    valid = [row for row in rows if row.get("valid_result")]
    margins = [float(row["margin_pos_stress"]) for row in valid if row.get("margin_pos_stress") is not None]
    positive_scores = [float(row["score_positive"]) for row in valid if row.get("score_positive") is not None]
    stress_scores = [float(row["score_stress"]) for row in valid if row.get("score_stress") is not None]
    preserve_rows = [row for row in valid if row.get("score_preserve") is not None]
    scores = []
    for key in ("score_positive", "score_stress", "score_preserve"):
        scores.extend(row.get(key) for row in rows if row.get(key) is not None)
    return {
        "model_alias": model_alias,
        "adapter_type": adapter_type,
        "n_rows": len(rows),
        "evaluated_samples": len({row.get("subset_id") for row in rows}),
        "accuracy": rate(valid, lambda row: row.get("is_correct") is True),
        "valid_score_count": len(valid),
        "score_nan_rate": rate(scores, lambda value: math.isnan(float(value))) if scores else None,
        "score_inf_rate": rate(scores, lambda value: math.isinf(float(value))) if scores else None,
        "mean_pos_stress_margin": mean(margins),
        "median_pos_stress_margin": median(margins),
        "margin_std": std(margins),
        "positive_score_mean": mean(positive_scores),
        "stress_score_mean": mean(stress_scores),
        "preserve_available_count": len(preserve_rows),
        "preserve_closer_than_stress_rate": rate(preserve_rows, lambda row: float(row["score_preserve"]) > float(row["score_stress"])),
        "warnings": "",
        "status": "PASS",
    }


def add_scope(row: dict[str, Any], scope: str, source: str = "", stress_type: str = "") -> dict[str, Any]:
    scoped = dict(row)
    scoped["scope"] = scope
    scoped["source"] = source
    scoped["stress_type"] = stress_type
    return scoped


def aggregate_rows(
    rows: list[dict[str, Any]],
    model_alias: str,
    adapter_type: str,
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    warnings_cfg = config.get("warnings", {}) or {}
    metrics_cfg = config.get("metrics", {}) or {}
    invalid_counts = as_bool(metrics_cfg.get("invalid_counts_as_incorrect", True))
    summarizer = (
        lambda subset: summarize_generative_rows(subset, model_alias, adapter_type, warnings_cfg, invalid_counts)
        if adapter_type == "generative_mllm"
        else summarize_scoring_rows(subset, model_alias, adapter_type)
    )
    overall = [add_scope(summarizer(rows), "overall")]

    by_source: list[dict[str, Any]] = []
    source_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        source_groups[str(row.get("source") or "")].append(row)
    for source, subset in sorted(source_groups.items()):
        by_source.append(add_scope(summarizer(subset), "source", source=source))

    by_stress: list[dict[str, Any]] = []
    stress_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        stress_groups[str(row.get("stress_type") or "")].append(row)
    for stress_type, subset in sorted(stress_groups.items()):
        by_stress.append(add_scope(summarizer(subset), "stress_type", stress_type=stress_type))

    by_source_stress: list[dict[str, Any]] = []
    cell_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        cell_groups[(str(row.get("source") or ""), str(row.get("stress_type") or ""))].append(row)
    for (source, stress_type), subset in sorted(cell_groups.items()):
        by_source_stress.append(add_scope(summarizer(subset), "source_stress_type", source=source, stress_type=stress_type))
    return overall, by_source, by_stress, by_source_stress


def model_output_paths(output_dir: Path, model_alias: str) -> dict[str, Path]:
    model_dir = output_dir / model_alias
    return {
        "raw": model_dir / "behavior_raw.jsonl",
        "normalized": model_dir / "behavior_normalized.jsonl",
        "summary_overall": model_dir / "behavior_summary_overall.csv",
        "summary_by_source": model_dir / "behavior_summary_by_source.csv",
        "summary_by_stress_type": model_dir / "behavior_summary_by_stress_type.csv",
        "summary_by_source_stress_type": model_dir / "behavior_summary_by_source_stress_type.csv",
        "report": model_dir / "behavior_report.md",
        "metadata": model_dir / "run_metadata.json",
        "model_preflight": model_dir / "model_preflight_summary.csv",
        "model_preflight_report": model_dir / "model_preflight_report.md",
    }


def combined_output_paths(output_dir: Path) -> dict[str, Path]:
    combined = output_dir / "combined"
    return {
        "normalized": combined / "behavior_all_models_normalized.jsonl",
        "overall": combined / "behavior_model_comparison_overall.csv",
        "by_source": combined / "behavior_model_comparison_by_source.csv",
        "by_stress_type": combined / "behavior_model_comparison_by_stress_type.csv",
        "by_source_stress_type": combined / "behavior_model_comparison_by_source_stress_type.csv",
        "report": combined / "e1_behavior_baseline_report.md",
        "latex_overall": combined / "table_behavior_overall_latex.tex",
        "latex_stress": combined / "table_behavior_by_stress_type_latex.tex",
        "metadata": output_dir / "run_metadata.json",
    }


def collect_output_paths(output_dir: Path, model_configs: list[dict[str, Any]], write_latex: bool) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for model_cfg in model_configs:
        for name, path in model_output_paths(output_dir, str(model_cfg["model_alias"])).items():
            paths[f"{model_cfg['model_alias']}.{name}"] = path
    for name, path in combined_output_paths(output_dir).items():
        if name.startswith("latex") and not write_latex:
            continue
        paths[f"combined.{name}"] = path
    return paths


def git_commit_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return ""


def run_metadata(config_path: Path, config: dict[str, Any], records: list[dict[str, Any]], model_configs: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit_hash(),
        "config_path": str(config_path),
        "resolved_config": config,
        "subset_path": str(config.get("subset_path")),
        "output_dir": str(config.get("output_dir")),
        "seed": config.get("seed"),
        "enabled_models": [model.get("model_alias") for model in model_configs],
        "adapter_types": [model.get("adapter_type") for model in model_configs],
        "sample_count": len(records),
        "prompt_version": config.get("behavior_conditions", {}).get("generative_mllm", {}).get("prompt_version", "v1"),
        "generation_parameters": {
            model.get("model_alias"): {
                "max_new_tokens": model.get("max_new_tokens"),
                "do_sample": model.get("do_sample"),
                "dtype": model.get("dtype"),
                "device": model.get("device"),
            }
            for model in model_configs
        },
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def write_model_report(path: Path, result: ModelRunResult, subset_path: str) -> None:
    overall = result.overall_rows[0] if result.overall_rows else {}
    lines = [
        "# E1 Behavior Baseline Model Report",
        "",
        f"- status: `{result.status}`",
        f"- model_alias: `{result.model_alias}`",
        f"- adapter_type: `{result.adapter_type}`",
        f"- subset path: `{subset_path}`",
        f"- evaluated samples: `{overall.get('evaluated_samples', 0)}`",
        f"- skipped samples: `{result.skipped_samples}`",
        "",
        "## Overall Metrics",
        "",
        "| metric | value |",
        "| --- | --- |",
    ]
    for key in METRIC_COLUMNS:
        if key in overall and key not in {"model_alias", "adapter_type", "scope", "source", "stress_type"}:
            lines.append(f"| {key} | {overall.get(key)} |")
    lines.extend(["", "## Source Breakdown", "", "| source | main metric | invalid / score issue |", "| --- | --- | --- |"])
    for row in result.by_source_rows:
        main = row.get("avg_pair_accuracy", row.get("accuracy"))
        issue = row.get("invalid_rate", row.get("score_nan_rate"))
        lines.append(f"| {row.get('source')} | {main} | {issue} |")
    lines.extend(["", "## Stress Type Breakdown", "", "| stress_type | main metric | invalid / score issue |", "| --- | --- | --- |"])
    for row in result.by_stress_rows:
        main = row.get("avg_pair_accuracy", row.get("accuracy"))
        issue = row.get("invalid_rate", row.get("score_nan_rate"))
        lines.append(f"| {row.get('stress_type')} | {main} | {issue} |")
    lines.extend(["", "## Warnings", ""])
    warnings = list(result.warnings)
    if overall.get("warnings"):
        warnings.extend(str(overall["warnings"]).split("; "))
    if warnings:
        lines.extend(f"- {warning}" for warning in sorted(set(w for w in warnings if w)))
    else:
        lines.append("- none")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_combined_report(path: Path, results: list[ModelRunResult], subset_path: str) -> None:
    lines = [
        "# E1 Behavior Baseline Report",
        "",
        f"- subset path: `{subset_path}`",
        f"- models evaluated: `{', '.join(result.model_alias for result in results)}`",
        "",
        "## Main Metric Table",
        "",
        "| model | adapter | status | evaluated | main metric | invalid/error | warnings |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    warnings: list[str] = []
    for result in results:
        overall = result.overall_rows[0] if result.overall_rows else {}
        main = overall.get("avg_pair_accuracy", overall.get("accuracy"))
        issue = overall.get("invalid_rate", overall.get("score_nan_rate"))
        warning_text = "; ".join([w for w in result.warnings if w] + ([overall.get("warnings")] if overall.get("warnings") else []))
        if warning_text:
            warnings.append(f"{result.model_alias}: {warning_text}")
        lines.append(
            f"| {result.model_alias} | {result.adapter_type} | {result.status} | "
            f"{overall.get('evaluated_samples', 0)} | {main} | {issue} | {warning_text or 'none'} |"
        )
    lines.extend(["", "## Readiness For E2", ""])
    if any(result.status == "FAIL" for result in results):
        lines.append("Status: `FAIL`. Do not run E2 until behavior failures are fixed.")
    elif warnings:
        lines.append("Status: `PASS_WITH_WARNINGS`. E2 can proceed after reviewing the warnings.")
    else:
        lines.append("Status: `PASS`. E1 normalized outputs are ready to join with latent metrics by `subset_id`.")
    lines.extend(["", "## Warnings By Model", ""])
    lines.extend(f"- {warning}" for warning in warnings) if warnings else lines.append("- none")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_latex_table(path: Path, rows: list[dict[str, Any]], group_column: str | None = None) -> None:
    headers = ["model_alias", "adapter_type"]
    if group_column:
        headers.append(group_column)
    headers.extend(["avg_pair_accuracy", "strict_swap_robust_accuracy", "accuracy", "invalid_rate", "mean_pos_stress_margin"])

    def escape(value: Any) -> str:
        text = "" if value is None else str(value)
        return text.replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("%", "\\%")

    lines = ["\\begin{tabular}{" + "l" * len(headers) + "}", "\\toprule", " & ".join(escape(header) for header in headers) + " \\\\", "\\midrule"]
    for row in rows:
        values = [escape(row.get(header, "")) for header in headers]
        lines.append(" & ".join(values) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_one_model(
    records: list[dict[str, Any]],
    model_cfg: dict[str, Any],
    config: dict[str, Any],
    args: argparse.Namespace,
) -> ModelRunResult:
    alias = str(model_cfg["model_alias"])
    adapter_type = str(model_cfg["adapter_type"])
    if args.dry_run:
        raw_rows: list[dict[str, Any]] = []
        normalized_rows: list[dict[str, Any]] = []
        warnings = ["dry run: model execution skipped"]
    elif adapter_type == "generative_mllm":
        raw_rows, normalized_rows, warnings = run_generative_model(records, model_cfg, config, args)
    else:
        raw_rows, normalized_rows, warnings = run_scoring_model(records, model_cfg, config, args)

    overall, by_source, by_stress, by_source_stress = aggregate_rows(raw_rows, alias, adapter_type, config)
    status = "FAIL" if any(row.get("execution_status") == "failed" for row in raw_rows) else overall[0].get("status", "PASS")
    if warnings and status == "PASS":
        status = "PASS_WITH_WARNINGS"
    preserve_available = sum(1 for row in records if row.get("preserve_caption"))
    preserve_rows = sum(1 for row in raw_rows if row.get("condition_name") == "positive_vs_preserve")
    skipped_samples = max(0, preserve_available - preserve_rows)
    return ModelRunResult(
        model_alias=alias,
        adapter_type=adapter_type,
        status=status,
        raw_rows=raw_rows,
        normalized_rows=normalized_rows,
        overall_rows=overall,
        by_source_rows=by_source,
        by_stress_rows=by_stress,
        by_source_stress_rows=by_source_stress,
        warnings=warnings,
        skipped_samples=skipped_samples,
    )


def write_model_outputs(output_dir: Path, result: ModelRunResult, metadata: dict[str, Any], subset_path: str) -> None:
    paths = model_output_paths(output_dir, result.model_alias)
    write_jsonl(paths["raw"], result.raw_rows)
    write_jsonl(paths["normalized"], result.normalized_rows)
    write_csv(paths["summary_overall"], result.overall_rows, METRIC_COLUMNS)
    write_csv(paths["summary_by_source"], result.by_source_rows, METRIC_COLUMNS)
    write_csv(paths["summary_by_stress_type"], result.by_stress_rows, METRIC_COLUMNS)
    write_csv(paths["summary_by_source_stress_type"], result.by_source_stress_rows, METRIC_COLUMNS)
    write_json(paths["metadata"], {**metadata, "model_alias": result.model_alias, "adapter_type": result.adapter_type})
    write_model_report(paths["report"], result, subset_path)


def write_combined_outputs(output_dir: Path, results: list[ModelRunResult], metadata: dict[str, Any], write_latex: bool) -> None:
    paths = combined_output_paths(output_dir)
    normalized = [row for result in results for row in result.normalized_rows]
    overall = [row for result in results for row in result.overall_rows]
    by_source = [row for result in results for row in result.by_source_rows]
    by_stress = [row for result in results for row in result.by_stress_rows]
    by_source_stress = [row for result in results for row in result.by_source_stress_rows]
    write_jsonl(paths["normalized"], normalized)
    write_csv(paths["overall"], overall, METRIC_COLUMNS)
    write_csv(paths["by_source"], by_source, METRIC_COLUMNS)
    write_csv(paths["by_stress_type"], by_stress, METRIC_COLUMNS)
    write_csv(paths["by_source_stress_type"], by_source_stress, METRIC_COLUMNS)
    write_json(paths["metadata"], metadata)
    write_combined_report(paths["report"], results, str(metadata.get("subset_path")))
    if write_latex:
        write_latex_table(paths["latex_overall"], overall)
        write_latex_table(paths["latex_stress"], by_stress, "stress_type")


def print_final_summary(
    command: str,
    config_path: Path,
    config: dict[str, Any],
    records: list[dict[str, Any]],
    results: list[ModelRunResult],
) -> None:
    print("E1 Behavior Baseline completed.")
    print("")
    print("Config:")
    print(f"- {config_path}")
    print("")
    print("Subset:")
    print(f"- path: {config.get('subset_path')}")
    print(f"- samples: {len(records)}")
    print("")
    print("Models evaluated:")
    for result in results:
        print(f"- {result.model_alias} ({result.adapter_type})")
    print("")
    print("Output directory:")
    print(f"- {config.get('output_dir')}")
    print("")
    print("Key metrics per model:")
    for result in results:
        overall = result.overall_rows[0] if result.overall_rows else {}
        main = overall.get("avg_pair_accuracy", overall.get("accuracy"))
        strict = overall.get("strict_swap_robust_accuracy")
        invalid = overall.get("invalid_rate")
        margin = overall.get("mean_pos_stress_margin")
        preserve = overall.get("preserve_available_count")
        warnings = "; ".join([w for w in result.warnings if w] + ([overall.get("warnings")] if overall.get("warnings") else []))
        print(f"- model_alias: {result.model_alias}")
        print(f"  adapter_type: {result.adapter_type}")
        print(f"  evaluated_samples: {overall.get('evaluated_samples')}")
        print(f"  main_accuracy or avg_pair_accuracy: {main}")
        print(f"  strict_swap_robust_accuracy: {strict}")
        print(f"  invalid_rate: {invalid}")
        print(f"  mean_pos_stress_margin: {margin}")
        print(f"  preserve_available_count: {preserve}")
        print(f"  warnings: {warnings or 'none'}")
    print("")
    print("Reports:")
    print(f"- {Path(config['output_dir']) / 'combined' / 'e1_behavior_baseline_report.md'}")
    for result in results:
        print(f"- {Path(config['output_dir']) / result.model_alias / 'behavior_report.md'}")
    print("")
    print("Recommended next step:")
    print("If E1 passes, run E2 Behavior-Latent Decoupling using the E1 normalized behavior outputs joined by subset_id.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--model-alias", action="append")
    parser.add_argument("--adapter-type", choices=sorted(VALID_ADAPTER_TYPES))
    parser.add_argument("--debug-max-samples", type=int)
    parser.add_argument("--skip-preserve", action="store_true")
    parser.add_argument("--skip-swapped", action="store_true")
    parser.add_argument("--enabled-models")
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bars.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config)
    config = read_config(config_path)
    output_dir = Path(config.get("output_dir", "outputs/s3e/e1_behavior_baseline"))
    config["output_dir"] = str(output_dir)
    overwrite = args.overwrite or as_bool(config.get("overwrite", False))
    model_configs = select_model_configs(config, args)
    write_latex = as_bool(config.get("report", {}).get("write_latex_ready_tables", True))
    ensure_writable(collect_output_paths(output_dir, model_configs, write_latex), overwrite, args.dry_run)

    subset_path = Path(config["subset_path"])
    records = load_jsonl(subset_path)
    records = attach_resolved_image_paths(records, config)
    records = choose_records(records, config, args)
    validate_subset_records(records)
    metadata = run_metadata(config_path, config, records, model_configs)

    if args.dry_run:
        results = [
            run_one_model(records, model_cfg, config, args)
            for model_cfg in tqdm(
                model_configs,
                desc="E1 models",
                unit="model",
                disable=not progress_enabled(args),
            )
        ]
    else:
        results = []
        for model_cfg in tqdm(
            model_configs,
            desc="E1 models",
            unit="model",
            disable=not progress_enabled(args),
        ):
            result = run_one_model(records, model_cfg, config, args)
            write_model_outputs(output_dir, result, metadata, str(subset_path))
            results.append(result)
        write_combined_outputs(output_dir, results, metadata, write_latex)

    command = "python scripts/run_s3e_e1_behavior_baseline.py --config " + args.config
    if args.overwrite:
        command += " --overwrite"
    if args.model_alias:
        command += "".join(f" --model-alias {alias}" for alias in args.model_alias)
    if args.debug_max_samples:
        command += f" --debug-max-samples {args.debug_max_samples}"
    print_final_summary(command, config_path, config, records, results)


if __name__ == "__main__":
    main()
