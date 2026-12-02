#!/usr/bin/env python3
"""Run E0: S3E Sanity Check Suite.

This is a protocol validation suite for the fixed S3E stratified subset. It is
not a main-result experiment and does not introduce stress severity labels.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.indicators.compression import compute_compression_metrics
from src.indicators.structural_shift import compute_shift_profile
from src.models.open_model import OpenModel
from src.models.registry import get_model, list_models, register_from_config
from src.pipeline.image_resolution import ImageResolutionConfig, resolve_image_path


VALID_SOURCES = {"sugarcrepe", "aro", "aro_relation", "aro_order", "winoground"}
VALID_STRESS_TYPES = {"object", "attribute", "relation", "order", "compositional"}
LEAKAGE_PATTERNS = (
    "A:",
    "B:",
    "correct answer",
    "wrong answer",
    "the correct caption is",
    "the answer is",
)


@dataclass
class CheckResult:
    name: str
    status: str
    key_metric: str = ""
    notes: str = ""


@dataclass
class DataSanityResult:
    status: str
    summary_rows: list[dict[str, Any]]
    invalid_rows: list[dict[str, Any]]
    image_failures: list[dict[str, Any]]
    warnings: list[str] = field(default_factory=list)


@dataclass
class BehaviorResult:
    status: str
    sample_rows: list[dict[str, Any]]
    raw_rows: list[dict[str, Any]]
    summary_rows: list[dict[str, Any]]
    warnings: list[str] = field(default_factory=list)


@dataclass
class LatentResult:
    status: str
    sample_rows: list[dict[str, Any]]
    summary_rows: list[dict[str, Any]]
    metric_rows: list[dict[str, Any]]
    failure_rows: list[dict[str, Any]]
    warnings: list[str] = field(default_factory=list)


@dataclass
class InterventionResult:
    status: str
    raw_rows: list[dict[str, Any]]
    summary_rows: list[dict[str, Any]]
    warnings: list[str] = field(default_factory=list)


def read_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a YAML mapping: {path}")
    return data


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected object at {path}:{line_number}")
            rows.append(row)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys: list[str] = []
        seen: set[str] = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    keys.append(key)
                    seen.add(key)
        fieldnames = keys or ["empty"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _split_path_env(value: str | None) -> tuple[Path, ...]:
    if not value:
        return ()
    parts = re.split(r"[:,]", value)
    return tuple(_expand_path(part.strip()) for part in parts if part.strip())


def _expand_path(value: Any) -> Path:
    return Path(os.path.expandvars(str(value))).expanduser()


def _configured_paths(values: Any) -> tuple[Path, ...]:
    if values in (None, "", []):
        return ()
    if isinstance(values, (str, Path)):
        return (_expand_path(values),)
    return tuple(_expand_path(value) for value in values if value)


def image_resolution_config(config: dict[str, Any]) -> ImageResolutionConfig:
    image_cfg = config.get("image_resolution", {}) or {}
    hf_cache = Path.home() / ".cache" / "huggingface" / "datasets"
    roots = (
        _configured_paths(image_cfg.get("image_roots"))
        + _configured_paths(image_cfg.get("semanticstress_image_roots"))
        + _split_path_env(os.environ.get("S3E_IMAGE_ROOTS"))
        + _split_path_env(os.environ.get("INSTABILITY_IMAGE_ROOTS"))
        + _split_path_env(os.environ.get("S3E_SEMANTICSTRESS_IMAGE_ROOTS"))
    )
    coco_roots = _configured_paths(image_cfg.get("coco_roots")) + _split_path_env(
        os.environ.get("S3E_COCO_ROOTS")
    )
    winoground_roots = _configured_paths(image_cfg.get("winoground_roots")) + _split_path_env(
        os.environ.get("S3E_WINOGROUND_ROOTS")
    )
    aro_roots = _configured_paths(image_cfg.get("aro_roots")) + _split_path_env(
        os.environ.get("S3E_ARO_ROOTS")
    )
    extra_roots = _configured_paths(image_cfg.get("extra_roots")) + aro_roots + roots
    return ImageResolutionConfig(
        coco_roots=coco_roots + roots,
        winoground_roots=winoground_roots + roots,
        extra_roots=extra_roots,
        sugarcrepe_replace_att_cache_dirs=_configured_paths(image_cfg.get("sugarcrepe_replace_att_cache_dirs")) or (hf_cache / "HuggingFaceM4___sugar_crepe_replace_att",),
        sugarcrepe_swap_obj_cache_dirs=_configured_paths(image_cfg.get("sugarcrepe_swap_obj_cache_dirs")) or (hf_cache / "HuggingFaceM4___sugar_crepe_swap_obj",),
        winoground_cache_dirs=_configured_paths(image_cfg.get("winoground_cache_dirs")) or (hf_cache / "facebook___winoground",),
        aro_relation_cache_dirs=_configured_paths(image_cfg.get("aro_relation_cache_dirs")) or (hf_cache / "gowitheflow___aro-visual-relation",),
        aro_attribution_cache_dirs=_configured_paths(image_cfg.get("aro_attribution_cache_dirs")),
        aro_order_cache_dirs=_configured_paths(image_cfg.get("aro_order_cache_dirs")) or (hf_cache / "gowitheflow___aro-coco-order",),
        sugarcrepe_extracted_root=Path(image_cfg["sugarcrepe_extracted_root"]).expanduser() if image_cfg.get("sugarcrepe_extracted_root") else None,
        winoground_extracted_root=Path(image_cfg["winoground_extracted_root"]).expanduser() if image_cfg.get("winoground_extracted_root") else None,
        aro_extracted_root=Path(image_cfg["aro_extracted_root"]).expanduser() if image_cfg.get("aro_extracted_root") else None,
    )


def _resolver_record(record: dict[str, Any]) -> dict[str, Any]:
    metadata = dict(record.get("metadata") or {})
    source = str(record.get("source") or "")
    resolver_source = "aro" if source in {"aro_relation", "aro_order"} else source
    source_subset = metadata.get("source_subset")
    if not source_subset:
        if source == "aro_relation":
            source_subset = "relation"
        elif source == "aro_order":
            source_subset = "order"
        elif source == "winoground":
            source_subset = "compositional"
        else:
            source_subset = record.get("stress_type")
    resolver_metadata = dict(metadata)
    resolver_metadata.setdefault("source_metadata", dict(metadata))
    resolver_metadata.setdefault("sample_id", record.get("original_sample_id") or record.get("sample_id") or record.get("subset_id"))
    return {
        **record,
        "source": resolver_source,
        "subset": source_subset,
        "image_filename": metadata.get("image_filename"),
        "image_reference": metadata.get("image_reference") or record.get("image_id"),
        "image_path_hint": metadata.get("image_path_hint") or record.get("image_path"),
        "metadata": resolver_metadata,
    }


def resolve_record_image_path(record: dict[str, Any], config: ImageResolutionConfig) -> tuple[str | None, str]:
    current = record.get("image_path")
    if current:
        current_path = Path(str(current)).expanduser()
        if current_path.exists() and current_path.is_file():
            return str(current_path), "existing_path"
        for root in config.extra_roots + config.coco_roots + config.winoground_roots:
            candidate = root / current_path
            if candidate.exists() and candidate.is_file():
                return str(candidate), "configured_root"
    result = resolve_image_path(_resolver_record(record), config)
    return result.image_path, result.image_resolution_status


def attach_resolved_image_paths(records: list[dict[str, Any]], config: dict[str, Any]) -> list[dict[str, Any]]:
    resolver_config = image_resolution_config(config)
    resolved = []
    for record in records:
        row = dict(record)
        image_path, status = resolve_record_image_path(row, resolver_config)
        row["resolved_image_path"] = image_path
        row["image_resolution_status"] = status
        if image_path:
            row["image_path"] = image_path
        resolved.append(row)
    return resolved


def output_paths(output_dir: Path) -> dict[str, Path]:
    return {
        "data_summary": output_dir / "data_sanity_summary.csv",
        "data_report": output_dir / "data_sanity_report.md",
        "invalid_records": output_dir / "invalid_records.csv",
        "image_failures": output_dir / "image_load_failures.csv",
        "model_preflight": output_dir / "model_preflight_summary.csv",
        "model_preflight_report": output_dir / "model_preflight_report.md",
        "behavior_sample": output_dir / "behavior_sanity_sample.jsonl",
        "behavior_raw": output_dir / "behavior_sanity_raw.jsonl",
        "behavior_summary": output_dir / "behavior_sanity_summary.csv",
        "behavior_failures": output_dir / "behavior_sanity_failures.csv",
        "behavior_report": output_dir / "behavior_sanity_report.md",
        "latent_sample": output_dir / "latent_sanity_sample.jsonl",
        "latent_summary": output_dir / "latent_sanity_summary.csv",
        "latent_metric_summary": output_dir / "latent_metric_sanity_summary.csv",
        "latent_report": output_dir / "latent_sanity_report.md",
        "latent_failures": output_dir / "latent_sanity_failures.jsonl",
        "intervention_raw": output_dir / "intervention_sanity_raw.jsonl",
        "intervention_summary": output_dir / "intervention_sanity_summary.csv",
        "intervention_report": output_dir / "intervention_sanity_report.md",
        "combined_report": output_dir / "s3e_sanity_check_report.md",
    }


def ensure_writable(paths: dict[str, Path], overwrite: bool, dry_run: bool) -> None:
    if dry_run:
        return
    existing = [path for path in paths.values() if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Output file already exists; use --overwrite to replace: "
            + ", ".join(str(path) for path in existing)
        )


def parse_ab_choice(raw_output: Any) -> dict[str, Any]:
    raw = "" if raw_output is None else str(raw_output).strip()
    if not raw:
        return {
            "raw_output": raw,
            "parsed_choice": None,
            "parse_status": "invalid",
            "parse_reason": "empty_output",
        }

    normalized = raw.strip()
    lowered = normalized.lower()
    if re.search(r"\b(a\s+and\s+b|b\s+and\s+a|both|neither)\b", lowered):
        return {
            "raw_output": raw,
            "parsed_choice": None,
            "parse_status": "ambiguous",
            "parse_reason": "both_or_neither",
        }

    final_patterns = [
        r"(?:final answer|answer|the answer is|i choose|choose|caption)\s*[:\-]?\s*([AB])\b",
        r"\b([AB])\s*(?:is my answer|is correct|is better|matches better)\b",
        r"^\s*([AB])\s*[\.\)]?\s*$",
        r"\b([AB])\s*[\.\)]?\s*$",
    ]
    matches: list[str] = []
    for pattern in final_patterns:
        found = re.findall(pattern, normalized, flags=re.IGNORECASE)
        matches.extend(choice.upper() for choice in found if choice.upper() in {"A", "B"})
    if matches:
        final = matches[-1]
        return {
            "raw_output": raw,
            "parsed_choice": final,
            "parse_status": "valid",
            "parse_reason": "clear_final_answer",
        }

    tokens = re.findall(r"\b([AB])\b", normalized, flags=re.IGNORECASE)
    unique = {token.upper() for token in tokens}
    if len(unique) == 1:
        return {
            "raw_output": raw,
            "parsed_choice": tokens[-1].upper(),
            "parse_status": "valid",
            "parse_reason": "single_choice_token",
        }
    if len(unique) > 1:
        return {
            "raw_output": raw,
            "parsed_choice": None,
            "parse_status": "ambiguous",
            "parse_reason": "multiple_choice_tokens",
        }
    return {
        "raw_output": raw,
        "parsed_choice": None,
        "parse_status": "invalid",
        "parse_reason": "no_choice_token",
    }


def build_choice_prompt(caption_a: str, caption_b: str, *, text_only: bool = False) -> str:
    prefix = (
        "No image is provided. Choose based only on the two captions as text.\n"
        if text_only
        else ""
    )
    return (
        f"{prefix}Caption A: {caption_a}\n"
        f"Caption B: {caption_b}\n"
        "Which caption better matches the image? Answer only A or B."
    )


def build_behavior_condition(sample: dict[str, Any], condition_name: str, shuffled_image: dict[str, Any] | None = None) -> dict[str, Any] | None:
    positive = str(sample.get("positive_caption") or "")
    stress = str(sample.get("stress_caption") or "")
    preserve = sample.get("preserve_caption")
    random_negative = sample.get("random_negative_caption")
    image_id = sample.get("image_id")
    image_path = sample.get("image_path")
    expected_choice: str | None = None
    text_only = False

    if condition_name == "image_text_original":
        caption_a, caption_b = positive, stress
        expected_choice = "A"
    elif condition_name == "image_text_swapped":
        caption_a, caption_b = stress, positive
        expected_choice = "B"
    elif condition_name == "text_only_original":
        caption_a, caption_b = positive, stress
        text_only = True
    elif condition_name == "image_shuffled_original":
        caption_a, caption_b = positive, stress
        if shuffled_image is not None:
            image_id = shuffled_image.get("image_id")
            image_path = shuffled_image.get("image_path")
    elif condition_name == "positive_vs_preserve":
        if not preserve:
            return None
        caption_a, caption_b = positive, str(preserve)
    elif condition_name == "positive_vs_random_negative":
        if not random_negative:
            return None
        caption_a, caption_b = positive, str(random_negative)
        expected_choice = "A"
    else:
        raise ValueError(f"Unknown behavior condition: {condition_name}")

    return {
        "subset_id": sample["subset_id"],
        "source": sample.get("source"),
        "stress_type": sample.get("stress_type"),
        "condition_name": condition_name,
        "image_id": image_id,
        "image_path": image_path,
        "caption_A": caption_a,
        "caption_B": caption_b,
        "expected_choice": expected_choice,
        "prompt": build_choice_prompt(caption_a, caption_b, text_only=text_only),
        "text_only": text_only,
    }


def deterministic_stratified_sample(
    records: list[dict[str, Any]],
    max_samples: int,
    seed: int,
    strata_keys: list[str] | tuple[str, ...] = ("source", "stress_type"),
) -> list[dict[str, Any]]:
    if max_samples <= 0:
        return []
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        key = tuple(record.get(name) for name in strata_keys)
        groups[key].append(record)
    rng = random.Random(seed)
    keys = sorted(groups)
    quota = max_samples // max(1, len(keys))
    remainder = max_samples % max(1, len(keys))
    selected: list[dict[str, Any]] = []
    leftovers: list[dict[str, Any]] = []
    for index, key in enumerate(keys):
        group = sorted(groups[key], key=lambda row: row.get("subset_id", ""))
        rng.shuffle(group)
        take = min(len(group), quota + (1 if index < remainder else 0))
        selected.extend(group[:take])
        leftovers.extend(group[take:])
    if len(selected) < max_samples:
        rng.shuffle(leftovers)
        selected.extend(leftovers[: max_samples - len(selected)])
    return sorted(selected[:max_samples], key=lambda row: row.get("subset_id", ""))


def image_shuffle_map(samples: list[dict[str, Any]], seed: int) -> dict[str, dict[str, Any]]:
    if len(samples) < 2:
        return {sample["subset_id"]: sample for sample in samples}
    rng = random.Random(seed)
    shuffled = list(samples)
    for _ in range(10):
        rng.shuffle(shuffled)
        if all(a["subset_id"] != b["subset_id"] for a, b in zip(samples, shuffled, strict=True)):
            break
    if any(a["subset_id"] == b["subset_id"] for a, b in zip(samples, shuffled, strict=True)):
        shuffled = shuffled[1:] + shuffled[:1]
    return {sample["subset_id"]: shuffled[index] for index, sample in enumerate(samples)}


def load_image(path: Any) -> Image.Image:
    if not path:
        raise FileNotFoundError("missing image_path")
    return Image.open(path).convert("RGB")


def run_data_sanity(records: list[dict[str, Any]], config: dict[str, Any], output_dir: Path, dry_run: bool) -> DataSanityResult:
    data_cfg = config.get("data_sanity", {})
    check_image_loadability = as_bool(data_cfg.get("check_image_loadability", True))
    check_caption_leakage = as_bool(data_cfg.get("check_caption_leakage", True))
    max_image_failures = int(data_cfg.get("max_image_load_failures_to_log", 100))
    subset_counts = Counter(row.get("subset_id") for row in records)
    original_counts = Counter(row.get("original_sample_id") for row in records if row.get("original_sample_id"))
    image_counts = Counter((row.get("image_id") or row.get("image_path")) for row in records if row.get("image_id") or row.get("image_path"))
    source_counts = Counter(row.get("source") or "<missing>" for row in records)
    type_counts = Counter(row.get("stress_type") or "<missing>" for row in records)
    cell_counts = Counter((row.get("source") or "<missing>", row.get("stress_type") or "<missing>") for row in records)

    invalid_rows: list[dict[str, Any]] = []
    leakage_rows: list[dict[str, Any]] = []
    image_failures: list[dict[str, Any]] = []
    for row in records:
        reasons: list[str] = []
        if subset_counts.get(row.get("subset_id"), 0) > 1:
            reasons.append("duplicate_subset_id")
        if not row.get("image_id"):
            reasons.append("missing_image_id")
        if not row.get("image_path"):
            reasons.append("missing_image_path")
        if not str(row.get("positive_caption") or "").strip():
            reasons.append("missing_positive_caption")
        if not str(row.get("stress_caption") or "").strip():
            reasons.append("missing_stress_caption")
        if row.get("source") not in VALID_SOURCES:
            reasons.append("unknown_source")
        if row.get("stress_type") not in VALID_STRESS_TYPES:
            reasons.append("unknown_stress_type")
        for field in ("positive_caption", "preserve_caption", "stress_caption"):
            text = str(row.get(field) or "")
            if row.get(field) is not None and not text.strip():
                reasons.append(f"empty_{field}")
            if check_caption_leakage:
                lowered = text.lower()
                hits = [pattern for pattern in LEAKAGE_PATTERNS if pattern.lower() in lowered]
                if hits:
                    leakage_rows.append({
                        "subset_id": row.get("subset_id"),
                        "field": field,
                        "patterns": ";".join(hits),
                    })
        if reasons:
            invalid_rows.append({
                "subset_id": row.get("subset_id"),
                "original_sample_id": row.get("original_sample_id"),
                "source": row.get("source"),
                "stress_type": row.get("stress_type"),
                "reasons": ";".join(sorted(set(reasons))),
            })

        if check_image_loadability and row.get("image_path"):
            try:
                with Image.open(row["image_path"]) as image:
                    image.verify()
            except Exception as exc:
                if len(image_failures) < max_image_failures:
                    image_failures.append({
                        "subset_id": row.get("subset_id"),
                        "image_id": row.get("image_id"),
                        "image_path": row.get("image_path"),
                        "error": str(exc),
                    })

    preserve_count = sum(1 for row in records if str(row.get("preserve_caption") or "").strip())
    unique_images = len(image_counts)
    duplicate_images = sum(count - 1 for count in image_counts.values() if count > 1)
    unknown_source_count = sum(count for value, count in source_counts.items() if value not in VALID_SOURCES)
    unknown_type_count = sum(count for value, count in type_counts.items() if value not in VALID_STRESS_TYPES)

    summary_rows: list[dict[str, Any]] = [
        {"metric": "total_records", "value": len(records), "scope": "global"},
        {"metric": "valid_records", "value": len(records) - len(invalid_rows), "scope": "global"},
        {"metric": "invalid_records", "value": len(invalid_rows), "scope": "global"},
        {"metric": "unique_images", "value": unique_images, "scope": "global"},
        {"metric": "duplicate_image_count", "value": duplicate_images, "scope": "global"},
        {"metric": "preserve_available_count", "value": preserve_count, "scope": "global"},
        {"metric": "preserve_available_rate", "value": preserve_count / len(records) if records else 0.0, "scope": "global"},
        {"metric": "unknown_source_count", "value": unknown_source_count, "scope": "global"},
        {"metric": "unknown_stress_type_count", "value": unknown_type_count, "scope": "global"},
        {"metric": "image_load_failures", "value": len(image_failures), "scope": "global"},
        {"metric": "caption_leakage_warnings", "value": len(leakage_rows), "scope": "global"},
    ]
    for source, count in sorted(source_counts.items()):
        summary_rows.append({"metric": "count_by_source", "value": count, "scope": source})
    for stress_type, count in sorted(type_counts.items()):
        summary_rows.append({"metric": "count_by_stress_type", "value": count, "scope": stress_type})
    for (source, stress_type), count in sorted(cell_counts.items()):
        summary_rows.append({"metric": "count_by_source_stress_type", "value": count, "scope": f"{source}.{stress_type}"})

    warnings = []
    if len(invalid_rows) > 0:
        warnings.append("invalid records detected")
    if image_failures:
        warnings.append("image load failures detected")
    if leakage_rows:
        warnings.append("caption leakage patterns detected")
    status = "FAIL" if any("missing_positive_caption" in row["reasons"] or "missing_stress_caption" in row["reasons"] for row in invalid_rows) else ("PASS_WITH_WARNINGS" if warnings else "PASS")

    if not dry_run:
        write_csv(output_dir / "data_sanity_summary.csv", summary_rows)
        write_csv(output_dir / "invalid_records.csv", invalid_rows, ["subset_id", "original_sample_id", "source", "stress_type", "reasons"])
        write_csv(output_dir / "image_load_failures.csv", image_failures, ["subset_id", "image_id", "image_path", "error"])
        write_data_report(output_dir / "data_sanity_report.md", summary_rows, invalid_rows, image_failures, leakage_rows, status, warnings)

    return DataSanityResult(status, summary_rows, invalid_rows, image_failures, warnings)


def write_data_report(path: Path, summary_rows: list[dict[str, Any]], invalid_rows: list[dict[str, Any]], image_failures: list[dict[str, Any]], leakage_rows: list[dict[str, Any]], status: str, warnings: list[str]) -> None:
    metric = {row["metric"]: row["value"] for row in summary_rows if row["scope"] == "global"}
    cell_rows = [row for row in summary_rows if row["metric"] == "count_by_source_stress_type"]
    lines = [
        "# Data Sanity Report",
        "",
        f"- status: `{status}`",
        f"- total records: `{metric.get('total_records', 0)}`",
        f"- valid records: `{metric.get('valid_records', 0)}`",
        f"- invalid records: `{metric.get('invalid_records', 0)}`",
        f"- unique images: `{metric.get('unique_images', 0)}`",
        f"- duplicate image count: `{metric.get('duplicate_image_count', 0)}`",
        f"- preserve availability: `{metric.get('preserve_available_count', 0)}` / `{metric.get('total_records', 0)}` (`{metric.get('preserve_available_rate', 0)}`)",
        f"- unknown source count: `{metric.get('unknown_source_count', 0)}`",
        f"- unknown stress type count: `{metric.get('unknown_stress_type_count', 0)}`",
        f"- image load failures: `{len(image_failures)}`",
        f"- leakage warnings: `{len(leakage_rows)}`",
        "",
        "## Counts By Source And Stress Type",
        "",
        "| source.stress_type | count |",
        "| --- | --- |",
    ]
    for row in cell_rows:
        lines.append(f"| {row['scope']} | {row['value']} |")
    lines.extend(["", "## Warnings", ""])
    if warnings:
        lines.extend(f"- {warning}" for warning in warnings)
    else:
        lines.append("- none")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def resolve_model(model_cfg: dict[str, Any]) -> Any:
    for config_path in ("configs/models.yaml", "configs/models.paper.yaml"):
        if Path(config_path).exists():
            register_from_config(config_path)

    model_id = model_cfg.get("model_name_or_path")
    aliases = [
        model_cfg.get("anchor_model_tag"),
        model_cfg.get("model_name"),
    ]
    if not model_id:
        aliases.extend(["qwen3-vl-4b", "qwen3-vl-8b"])
    available = set(list_models())
    for alias in aliases:
        if alias in available:
            return get_model(
                alias,
                device=model_cfg.get("device", "auto"),
                dtype=model_cfg.get("dtype", "auto"),
                max_new_tokens=model_cfg.get("max_new_tokens", 8),
            )

    family = str(model_cfg.get("model_family", "qwen3_vl")).replace("_", "-")
    if not model_id:
        raise ValueError("model.model_name_or_path is required when no local model alias is available")
    return OpenModel(
        name=model_cfg.get("anchor_model_tag") or "s3e_sanity_anchor",
        family=family,
        size=str(model_cfg.get("size", "anchor")),
        hf_model_id=model_id,
        device=model_cfg.get("device", "auto"),
        dtype=model_cfg.get("dtype", "auto"),
        max_new_tokens=int(model_cfg.get("max_new_tokens", 8)),
    )


def run_model_preflight(model: Any | None, output_dir: Path, dry_run: bool) -> dict[str, Any]:
    """Load the anchor model once and record the exact setup result."""
    if model is None:
        row = {
            "status": "SKIPPED",
            "model_name": "skipped",
            "model_family": "",
            "model_id": "",
            "error_type": "",
            "error": "model skipped",
        }
    else:
        row = {
            "status": "PASS",
            "model_name": getattr(model, "name", ""),
            "model_family": getattr(model, "family", ""),
            "model_id": getattr(model, "hf_model_id", getattr(model, "model_id", "")),
            "error_type": "",
            "error": "",
        }
        try:
            model.load()
        except Exception as exc:
            row.update({
                "status": "FAIL",
                "error_type": type(exc).__name__,
                "error": str(exc),
            })
    if not dry_run:
        write_csv(output_dir / "model_preflight_summary.csv", [row])
        write_model_preflight_report(output_dir / "model_preflight_report.md", row)
    return row


def write_model_preflight_report(path: Path, row: dict[str, Any]) -> None:
    lines = [
        "# Model Preflight Report",
        "",
        f"- status: `{row.get('status')}`",
        f"- model name: `{row.get('model_name')}`",
        f"- model family: `{row.get('model_family')}`",
        f"- model id: `{row.get('model_id')}`",
        f"- error type: `{row.get('error_type')}`",
        "",
        "## Error",
        "",
        "```text",
        str(row.get("error") or "none"),
        "```",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def model_raw_output(result: Any) -> str:
    raw = getattr(result, "raw_response", result)
    if isinstance(raw, dict):
        chosen = getattr(result, "chosen", None)
        if chosen == "agree":
            return "A"
        if chosen == "stress":
            return "B"
        return json.dumps(raw, sort_keys=True)
    return str(raw)


def parse_prediction_result(result: Any) -> tuple[str, dict[str, Any]]:
    """Parse a model result, falling back to the wrapper's structured choice.

    Existing S3E model wrappers already return ``chosen='agree'|'stress'``.
    E0 still records and parses raw generations, but this fallback prevents a
    valid wrapper-level choice from being misreported as a parser failure when a
    backend returns an empty or non-standard raw payload.
    """
    raw_output = model_raw_output(result)
    parsed = parse_ab_choice(raw_output)
    if parsed.get("parse_status") == "valid":
        return raw_output, parsed

    chosen = getattr(result, "chosen", None)
    if chosen in {"agree", "stress"}:
        return raw_output, {
            "raw_output": raw_output,
            "parsed_choice": "A" if chosen == "agree" else "B",
            "parse_status": "valid",
            "parse_reason": "model_chosen_fallback",
        }
    return raw_output, parsed


def run_behavior_sanity(records: list[dict[str, Any]], model: Any | None, config: dict[str, Any], output_dir: Path, dry_run: bool, skip_model: bool) -> BehaviorResult:
    behavior_cfg = config.get("behavior_sanity", {})
    seed = int(config.get("seed", 42))
    max_samples = int(behavior_cfg.get("max_samples", config.get("sample", {}).get("max_samples", 200)))
    eligible = [row for row in records if row.get("subset_id") and row.get("positive_caption") and row.get("stress_caption")]
    sample_rows = deterministic_stratified_sample(eligible, max_samples, seed)
    shuffle = image_shuffle_map(sample_rows, seed + 17)
    condition_names = []
    if as_bool(behavior_cfg.get("run_original_order", True)):
        condition_names.append("image_text_original")
    if as_bool(behavior_cfg.get("run_ab_swap", True)):
        condition_names.append("image_text_swapped")
    if as_bool(behavior_cfg.get("run_text_only", True)):
        condition_names.append("text_only_original")
    if as_bool(behavior_cfg.get("run_image_shuffle", True)):
        condition_names.append("image_shuffled_original")
    if as_bool(behavior_cfg.get("run_positive_vs_preserve", True)):
        condition_names.append("positive_vs_preserve")
    if as_bool(behavior_cfg.get("run_positive_vs_random_negative", False)):
        condition_names.append("positive_vs_random_negative")

    raw_rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    for sample in sample_rows:
        for condition_name in condition_names:
            condition = build_behavior_condition(
                sample,
                condition_name,
                shuffled_image=shuffle.get(sample["subset_id"]) if condition_name == "image_shuffled_original" else None,
            )
            if condition is None:
                continue
            parsed = {"parsed_choice": None, "parse_status": "invalid", "parse_reason": "not_run"}
            raw_output = ""
            is_correct = None
            execution_status = "not_run"
            execution_error = ""
            if skip_model or model is None:
                execution_status = "skipped"
                parsed = {"parsed_choice": None, "parse_status": "skipped", "parse_reason": "model_skipped"}
            elif condition["text_only"]:
                execution_status = "skipped"
                parsed = {"parsed_choice": None, "parse_status": "skipped", "parse_reason": "text_only_not_supported_by_model_wrapper"}
                raw_output = "SKIPPED_TEXT_ONLY"
            else:
                try:
                    image = load_image(condition["image_path"])
                    result = model.predict(image, condition["caption_A"], condition["caption_B"])
                    raw_output, parsed = parse_prediction_result(result)
                    execution_status = "ok"
                except Exception as exc:
                    raw_output = f"ERROR: {exc}"
                    execution_status = "failed"
                    execution_error = str(exc)
                    parsed = {"parsed_choice": None, "parse_status": "skipped", "parse_reason": "model_error"}
            if condition["expected_choice"] is not None and parsed.get("parsed_choice") is not None:
                is_correct = parsed["parsed_choice"] == condition["expected_choice"]
            raw_rows.append({
                "subset_id": condition["subset_id"],
                "source": condition["source"],
                "stress_type": condition["stress_type"],
                "condition_name": condition_name,
                "image_id": condition["image_id"],
                "image_path": condition["image_path"],
                "caption_A": condition["caption_A"],
                "caption_B": condition["caption_B"],
                "expected_choice": condition["expected_choice"],
                "raw_output": raw_output,
                "parsed_choice": parsed.get("parsed_choice"),
                "parse_status": parsed.get("parse_status"),
                "parse_reason": parsed.get("parse_reason"),
                "execution_status": execution_status,
                "execution_error": execution_error,
                "is_correct": is_correct,
                "model_name": getattr(model, "name", "skipped") if model is not None else "skipped",
                "prompt_version": behavior_cfg.get("prompt_version", "v1"),
            })

    summary_rows = behavior_summary(raw_rows)
    metric_map = {row["metric"]: row["value"] for row in summary_rows}
    if _num(metric_map.get("invalid_rate"), 0.0) > 0.2:
        warnings.append("invalid output rate is high")
    if _num(metric_map.get("model_error_rate"), 0.0) > 0:
        warnings.append("model/image execution failures detected")
    if max(_num(metric_map.get("A_preference_rate"), 0.0), _num(metric_map.get("B_preference_rate"), 0.0)) > 0.9:
        warnings.append("A/B preference is extreme")
    if metric_map.get("text_only_positive_choice_rate") not in (None, "") and metric_map.get("original_accuracy") not in (None, ""):
        if abs(float(metric_map["original_accuracy"]) - float(metric_map["text_only_positive_choice_rate"])) < 0.05:
            warnings.append("text-only positive-choice rate is close to image+text accuracy")
    status = "SKIPPED" if skip_model or model is None else ("PASS_WITH_WARNINGS" if warnings else "PASS")
    if any(row.get("execution_status") == "failed" for row in raw_rows):
        status = "FAIL"

    if not dry_run:
        write_jsonl(output_dir / "behavior_sanity_sample.jsonl", sample_rows)
        write_jsonl(output_dir / "behavior_sanity_raw.jsonl", raw_rows)
        write_csv(output_dir / "behavior_sanity_summary.csv", summary_rows)
        write_behavior_failures(output_dir / "behavior_sanity_failures.csv", raw_rows)
        write_behavior_report(output_dir / "behavior_sanity_report.md", summary_rows, status, warnings, raw_rows)
    return BehaviorResult(status, sample_rows, raw_rows, summary_rows, warnings)


def write_behavior_model_preflight_failure(records: list[dict[str, Any]], config: dict[str, Any], output_dir: Path, dry_run: bool, preflight: dict[str, Any]) -> BehaviorResult:
    behavior_cfg = config.get("behavior_sanity", {})
    seed = int(config.get("seed", 42))
    max_samples = int(behavior_cfg.get("max_samples", config.get("sample", {}).get("max_samples", 200)))
    eligible = [row for row in records if row.get("subset_id") and row.get("positive_caption") and row.get("stress_caption")]
    sample_rows = deterministic_stratified_sample(eligible, max_samples, seed)
    raw_rows: list[dict[str, Any]] = []
    summary_rows = [
        {"metric": "n_raw_rows", "value": 0},
        {"metric": "n_executed_rows", "value": 0},
        {"metric": "n_failed_rows", "value": 0},
        {"metric": "n_skipped_rows", "value": 0},
        {"metric": "original_accuracy", "value": None},
        {"metric": "swapped_accuracy", "value": None},
        {"metric": "A_preference_rate", "value": None},
        {"metric": "B_preference_rate", "value": None},
        {"metric": "invalid_rate", "value": None},
        {"metric": "parse_failure_rate", "value": None},
        {"metric": "model_error_rate", "value": 1.0},
        {"metric": "skipped_rate", "value": None},
        {"metric": "image_dependence_gap", "value": None},
        {"metric": "shuffle_dependence_gap", "value": None},
    ]
    warnings = [f"Model preflight failed: {preflight.get('error_type')}: {preflight.get('error')}"]
    if not dry_run:
        write_jsonl(output_dir / "behavior_sanity_sample.jsonl", sample_rows)
        write_jsonl(output_dir / "behavior_sanity_raw.jsonl", raw_rows)
        write_csv(output_dir / "behavior_sanity_summary.csv", summary_rows)
        write_behavior_failures(output_dir / "behavior_sanity_failures.csv", raw_rows)
        write_behavior_report(output_dir / "behavior_sanity_report.md", summary_rows, "FAIL", warnings, raw_rows)
    return BehaviorResult("FAIL", sample_rows, raw_rows, summary_rows, warnings)


def _num(value: Any, default: float | None = None) -> float | None:
    if value in (None, ""):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(parsed):
        return default
    return parsed


def rate(values: list[Any], predicate) -> float | None:
    if not values:
        return None
    return sum(1 for value in values if predicate(value)) / len(values)


def behavior_summary(raw_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in raw_rows:
        by_condition[row["condition_name"]].append(row)
    executed = [row for row in raw_rows if row.get("execution_status") == "ok"]
    failed = [row for row in raw_rows if row.get("execution_status") == "failed"]
    skipped = [row for row in raw_rows if row.get("execution_status") == "skipped"]
    parse_attempted = [row for row in executed if row["parse_status"] in {"valid", "invalid", "ambiguous"}]
    valid = [row for row in executed if row["parse_status"] == "valid"]
    original = by_condition.get("image_text_original", [])
    swapped = by_condition.get("image_text_swapped", [])
    text_only = by_condition.get("text_only_original", [])
    shuffled = by_condition.get("image_shuffled_original", [])
    preserve = by_condition.get("positive_vs_preserve", [])
    original_valid = [row for row in original if row["parse_status"] == "valid"]
    swapped_valid = [row for row in swapped if row["parse_status"] == "valid"]
    original_accuracy = rate(original_valid, lambda row: row.get("is_correct") is True)
    swapped_accuracy = rate(swapped_valid, lambda row: row.get("is_correct") is True)
    text_only_positive = rate([row for row in text_only if row["parse_status"] == "valid"], lambda row: row.get("parsed_choice") == "A")
    shuffled_positive = rate([row for row in shuffled if row["parse_status"] == "valid"], lambda row: row.get("parsed_choice") == "A")
    original_by_id = {row["subset_id"]: row.get("parsed_choice") for row in original_valid}
    swapped_by_id = {row["subset_id"]: row.get("parsed_choice") for row in swapped_valid}
    shared_ids = sorted(set(original_by_id) & set(swapped_by_id))
    swap_consistency = (
        sum(original_by_id[sid] == swapped_by_id[sid] for sid in shared_ids) / len(shared_ids)
        if shared_ids else None
    )
    rows = [
        {"metric": "n_raw_rows", "value": len(raw_rows)},
        {"metric": "n_executed_rows", "value": len(executed)},
        {"metric": "n_failed_rows", "value": len(failed)},
        {"metric": "n_skipped_rows", "value": len(skipped)},
        {"metric": "original_accuracy", "value": original_accuracy},
        {"metric": "swapped_accuracy", "value": swapped_accuracy},
        {"metric": "swap_consistency", "value": swap_consistency},
        {"metric": "A_preference_rate", "value": rate(valid, lambda row: row.get("parsed_choice") == "A")},
        {"metric": "B_preference_rate", "value": rate(valid, lambda row: row.get("parsed_choice") == "B")},
        {"metric": "invalid_rate", "value": rate(parse_attempted, lambda row: row.get("parse_status") != "valid")},
        {"metric": "parse_failure_rate", "value": rate(parse_attempted, lambda row: row.get("parse_status") != "valid")},
        {"metric": "model_error_rate", "value": rate(raw_rows, lambda row: row.get("execution_status") == "failed")},
        {"metric": "skipped_rate", "value": rate(raw_rows, lambda row: row.get("execution_status") == "skipped")},
        {"metric": "text_only_positive_choice_rate", "value": text_only_positive},
        {"metric": "image_shuffled_positive_choice_rate", "value": shuffled_positive},
        {"metric": "image_dependence_gap", "value": None if original_accuracy is None or text_only_positive is None else original_accuracy - text_only_positive},
        {"metric": "shuffle_dependence_gap", "value": None if original_accuracy is None or shuffled_positive is None else original_accuracy - shuffled_positive},
        {"metric": "preserve_A_preference_rate", "value": rate([row for row in preserve if row["parse_status"] == "valid"], lambda row: row.get("parsed_choice") == "A")},
        {"metric": "preserve_B_preference_rate", "value": rate([row for row in preserve if row["parse_status"] == "valid"], lambda row: row.get("parsed_choice") == "B")},
        {"metric": "preserve_invalid_rate", "value": rate([row for row in preserve if row.get("execution_status") == "ok"], lambda row: row.get("parse_status") != "valid")},
    ]
    return rows


def write_behavior_failures(path: Path, raw_rows: list[dict[str, Any]]) -> None:
    failure_rows = [
        {
            "subset_id": row.get("subset_id"),
            "condition_name": row.get("condition_name"),
            "source": row.get("source"),
            "stress_type": row.get("stress_type"),
            "image_id": row.get("image_id"),
            "image_path": row.get("image_path"),
            "parse_reason": row.get("parse_reason"),
            "execution_error": row.get("execution_error"),
        }
        for row in raw_rows
        if row.get("execution_status") == "failed"
    ]
    write_csv(
        path,
        failure_rows,
        [
            "subset_id",
            "condition_name",
            "source",
            "stress_type",
            "image_id",
            "image_path",
            "parse_reason",
            "execution_error",
        ],
    )


def _top_execution_errors(raw_rows: list[dict[str, Any]], limit: int = 5) -> list[tuple[str, int]]:
    counter = Counter(
        str(row.get("execution_error") or row.get("parse_reason") or "<missing>")
        for row in raw_rows
        if row.get("execution_status") == "failed"
    )
    return counter.most_common(limit)


def write_behavior_report(path: Path, summary_rows: list[dict[str, Any]], status: str, warnings: list[str], raw_rows: list[dict[str, Any]]) -> None:
    lines = ["# Behavior Sanity Report", "", f"- status: `{status}`", "", "| metric | value |", "| --- | --- |"]
    for row in summary_rows:
        lines.append(f"| {row['metric']} | {row['value']} |")
    lines.extend(["", "## Top Execution Errors", "", "| count | error |", "| --- | --- |"])
    top_errors = _top_execution_errors(raw_rows)
    if top_errors:
        for error, count in top_errors:
            lines.append(f"| {count} | `{error}` |")
    else:
        lines.append("| 0 | none |")
    lines.extend(["", "## Warnings", ""])
    lines.extend(f"- {warning}" for warning in warnings) if warnings else lines.append("- none")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def validate_latent_summary_schema(row: dict[str, Any]) -> None:
    required = {
        "subset_id",
        "condition",
        "layer",
        "n_tokens",
        "hidden_dim",
        "dtype",
        "has_nan",
        "has_inf",
        "mean_activation_norm",
        "std_activation_norm",
    }
    missing = sorted(required - set(row))
    if missing:
        raise ValueError(f"Latent summary row missing fields: {missing}")


def run_latent_sanity(records: list[dict[str, Any]], model: Any | None, config: dict[str, Any], output_dir: Path, dry_run: bool, skip_model: bool) -> LatentResult:
    latent_cfg = config.get("latent_sanity", {})
    seed = int(config.get("seed", 42))
    max_samples = int(latent_cfg.get("max_samples", 64))
    conditions = list(latent_cfg.get("conditions", ["positive", "preserve", "stress"]))
    eligible = [row for row in records if row.get("subset_id") and row.get("image_path") and row.get("positive_caption") and row.get("stress_caption")]
    sample_rows = deterministic_stratified_sample(eligible, max_samples, seed + 101)
    summary_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    pooled: dict[tuple[str, str], Any] = {}

    if skip_model or model is None:
        status = "SKIPPED"
    else:
        for sample in sample_rows:
            texts = {
                "positive": sample.get("positive_caption"),
                "preserve": sample.get("preserve_caption"),
                "stress": sample.get("stress_caption"),
            }
            for condition in conditions:
                text = texts.get(condition)
                if not text:
                    continue
                try:
                    image = load_image(sample.get("image_path"))
                    states = model.extract_hidden_states(image, str(text))
                    pooled[(sample["subset_id"], condition)] = states
                    for layer in states.layer_indices:
                        array = states.get_layer(layer)
                        norms = np.linalg.norm(array, axis=-1)
                        row = {
                            "subset_id": sample["subset_id"],
                            "source": sample.get("source"),
                            "stress_type": sample.get("stress_type"),
                            "condition": condition,
                            "layer": layer,
                            "n_tokens": int(array.shape[0]) if array.ndim >= 1 else 0,
                            "hidden_dim": int(array.shape[-1]) if array.ndim >= 1 else 0,
                            "dtype": str(array.dtype),
                            "device": "cpu_numpy",
                            "has_nan": bool(np.isnan(array).any()),
                            "has_inf": bool(np.isinf(array).any()),
                            "mean_activation_norm": float(np.mean(norms)) if norms.size else 0.0,
                            "std_activation_norm": float(np.std(norms)) if norms.size else 0.0,
                        }
                        validate_latent_summary_schema(row)
                        summary_rows.append(row)
                except Exception as exc:
                    failure_rows.append({
                        "subset_id": sample.get("subset_id"),
                        "condition": condition,
                        "error": str(exc),
                    })
        metric_rows = latent_metric_summary(pooled)
        warnings.extend(latent_warnings(summary_rows, metric_rows))
        status = "FAIL" if failure_rows else ("PASS_WITH_WARNINGS" if warnings else "PASS")

    if not dry_run:
        write_jsonl(output_dir / "latent_sanity_sample.jsonl", sample_rows)
        write_csv(output_dir / "latent_sanity_summary.csv", summary_rows)
        write_csv(output_dir / "latent_metric_sanity_summary.csv", metric_rows)
        write_jsonl(output_dir / "latent_sanity_failures.jsonl", failure_rows)
        write_latent_report(output_dir / "latent_sanity_report.md", summary_rows, metric_rows, failure_rows, status, warnings, getattr(model, "name", "skipped") if model else "skipped")
    return LatentResult(status, sample_rows, summary_rows, metric_rows, failure_rows, warnings)


def write_latent_model_preflight_failure(records: list[dict[str, Any]], config: dict[str, Any], output_dir: Path, dry_run: bool, preflight: dict[str, Any]) -> LatentResult:
    latent_cfg = config.get("latent_sanity", {})
    seed = int(config.get("seed", 42))
    max_samples = int(latent_cfg.get("max_samples", 64))
    eligible = [row for row in records if row.get("subset_id") and row.get("image_path") and row.get("positive_caption") and row.get("stress_caption")]
    sample_rows = deterministic_stratified_sample(eligible, max_samples, seed + 101)
    failure_rows = [
        {
            "subset_id": row.get("subset_id"),
            "condition": "model_preflight",
            "error": f"{preflight.get('error_type')}: {preflight.get('error')}",
        }
        for row in sample_rows
    ]
    warnings = [f"Model preflight failed: {preflight.get('error_type')}: {preflight.get('error')}"]
    if not dry_run:
        write_jsonl(output_dir / "latent_sanity_sample.jsonl", sample_rows)
        write_csv(output_dir / "latent_sanity_summary.csv", [])
        write_csv(output_dir / "latent_metric_sanity_summary.csv", [])
        write_jsonl(output_dir / "latent_sanity_failures.jsonl", failure_rows)
        write_latent_report(
            output_dir / "latent_sanity_report.md",
            [],
            [],
            failure_rows,
            "FAIL",
            warnings,
            str(preflight.get("model_name") or "unknown"),
        )
    return LatentResult("FAIL", sample_rows, [], [], failure_rows, warnings)


def latent_metric_summary(pooled: dict[tuple[str, str], Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    by_condition_layer: dict[tuple[str, int], list[np.ndarray]] = defaultdict(list)
    distances: dict[str, list[float]] = defaultdict(list)
    crash_layers: list[int] = []
    for (subset_id, condition), states in pooled.items():
        for layer in states.layer_indices:
            by_condition_layer[(condition, layer)].append(states.get_mean_pooled(layer))
    for (condition, layer), vectors in sorted(by_condition_layer.items()):
        if len(vectors) < 1:
            continue
        matrix = np.vstack(vectors)
        metrics = compute_compression_metrics(matrix)
        rows.append({
            "metric_scope": f"{condition}.layer_{layer}",
            "condition": condition,
            "layer": layer,
            "n_vectors": len(vectors),
            "pc1_variance": metrics.pc1_variance,
            "participation_ratio": metrics.participation_ratio,
            "k_at_90": metrics.k_at_90,
            "status": "computed",
        })
    subset_ids = sorted({subset_id for subset_id, _ in pooled})
    for subset_id in subset_ids:
        positive = pooled.get((subset_id, "positive"))
        preserve = pooled.get((subset_id, "preserve"))
        stress = pooled.get((subset_id, "stress"))
        if positive and stress:
            shared = sorted(set(positive.layer_indices) & set(stress.layer_indices))
            for layer in shared:
                distances["positive_stress"].append(float(np.linalg.norm(positive.get_mean_pooled(layer) - stress.get_mean_pooled(layer))))
            try:
                shift = compute_shift_profile(positive.states, stress.states)
                crash_layers.append(int(shift.crash_layer))
            except Exception:
                pass
        if positive and preserve:
            shared = sorted(set(positive.layer_indices) & set(preserve.layer_indices))
            for layer in shared:
                distances["positive_preserve"].append(float(np.linalg.norm(positive.get_mean_pooled(layer) - preserve.get_mean_pooled(layer))))
        if preserve and stress:
            shared = sorted(set(preserve.layer_indices) & set(stress.layer_indices))
            for layer in shared:
                distances["preserve_stress"].append(float(np.linalg.norm(preserve.get_mean_pooled(layer) - stress.get_mean_pooled(layer))))
    for name, values in sorted(distances.items()):
        rows.append({
            "metric_scope": name,
            "condition": name,
            "layer": "all",
            "n_vectors": len(values),
            "mean_distance": float(np.mean(values)) if values else None,
            "std_distance": float(np.std(values)) if values else None,
            "status": "computed" if values else "skipped",
        })
    if crash_layers:
        rows.append({
            "metric_scope": "crash_layer",
            "condition": "positive_stress",
            "layer": "all",
            "n_vectors": len(crash_layers),
            "mean_crash_layer": float(np.mean(crash_layers)),
            "min_crash_layer": int(min(crash_layers)),
            "max_crash_layer": int(max(crash_layers)),
            "status": "computed",
        })
    return rows


def latent_warnings(summary_rows: list[dict[str, Any]], metric_rows: list[dict[str, Any]]) -> list[str]:
    warnings = []
    if any(row.get("has_nan") for row in summary_rows):
        warnings.append("NaN detected in hidden states")
    if any(row.get("has_inf") for row in summary_rows):
        warnings.append("Inf detected in hidden states")
    pc1_values = [_num(row.get("pc1_variance")) for row in metric_rows if row.get("pc1_variance") is not None]
    pc1_values = [value for value in pc1_values if value is not None]
    if pc1_values and (all(value == 0 for value in pc1_values) or all(value == 1 for value in pc1_values)):
        warnings.append("PC1 values are degenerate")
    if any(row.get("participation_ratio") in (None, "", float("nan")) for row in metric_rows if "participation_ratio" in row):
        warnings.append("PR/effective-rank contains missing values")
    return warnings


def write_latent_report(path: Path, summary_rows: list[dict[str, Any]], metric_rows: list[dict[str, Any]], failures: list[dict[str, Any]], status: str, warnings: list[str], model_name: str) -> None:
    layers = sorted({row["layer"] for row in summary_rows})
    shapes = sorted({(row["n_tokens"], row["hidden_dim"]) for row in summary_rows})[:10]
    lines = [
        "# Latent Sanity Report",
        "",
        f"- status: `{status}`",
        f"- model name: `{model_name}`",
        f"- number of samples with summaries: `{len({row['subset_id'] for row in summary_rows})}`",
        f"- number of layers: `{len(layers)}`",
        f"- hidden shape examples: `{shapes}`",
        f"- NaN rows: `{sum(1 for row in summary_rows if row.get('has_nan'))}`",
        f"- Inf rows: `{sum(1 for row in summary_rows if row.get('has_inf'))}`",
        f"- failure rows: `{len(failures)}`",
        "",
        "## Metric Summary",
        "",
        "| scope | status | pc1 | pr | k90 | mean_distance |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in metric_rows:
        lines.append(
            f"| {row.get('metric_scope')} | {row.get('status')} | {row.get('pc1_variance', '')} | "
            f"{row.get('participation_ratio', '')} | {row.get('k_at_90', '')} | {row.get('mean_distance', '')} |"
        )
    lines.extend(["", "## Warnings", ""])
    lines.extend(f"- {warning}" for warning in warnings) if warnings else lines.append("- none")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_intervention_configs(sample_rows: list[dict[str, Any]], intervention_cfg: dict[str, Any], crash_or_peak_layer: int | None = None) -> list[dict[str, Any]]:
    layers = []
    for label in intervention_cfg.get("layers", ["early", "crash_or_peak", "late"]):
        if label == "early":
            layers.append({"layer_label": label, "layer": 0})
        elif label == "late":
            layers.append({"layer_label": label, "layer": -1})
        elif label == "crash_or_peak":
            layers.append({"layer_label": label, "layer": crash_or_peak_layer})
        else:
            layers.append({"layer_label": str(label), "layer": label})
    configs = []
    for sample in sample_rows:
        for alpha in intervention_cfg.get("alpha_values", [0.0, 1.0]):
            for direction in intervention_cfg.get("directions", ["random"]):
                for layer in layers:
                    configs.append({
                        "subset_id": sample["subset_id"],
                        "source": sample.get("source"),
                        "stress_type": sample.get("stress_type"),
                        "intervention_type": "activation_direction_removal",
                        "direction_type": direction,
                        "layer": layer["layer"],
                        "layer_label": layer["layer_label"],
                        "alpha": float(alpha),
                    })
    return configs


def run_intervention_sanity(records: list[dict[str, Any]], config: dict[str, Any], output_dir: Path, dry_run: bool, skip_model: bool) -> InterventionResult:
    intervention_cfg = config.get("intervention_sanity", {})
    seed = int(config.get("seed", 42))
    max_samples = int(intervention_cfg.get("max_samples", 32))
    sample_rows = deterministic_stratified_sample(records, max_samples, seed + 303)
    configs = build_intervention_configs(sample_rows, intervention_cfg)
    raw_rows = []
    for row in configs:
        raw_rows.append({
            **row,
            "baseline_output": None,
            "intervened_output": None,
            "baseline_choice": None,
            "intervened_choice": None,
            "changed_choice": None,
            "activation_norm_before": None,
            "activation_norm_after": None,
            "relative_norm_change": None,
            "parse_status": "skipped",
            "skip_reason": "no_concrete_intervention_hook_available",
        })
    no_op_configs = [row for row in configs if float(row["alpha"]) == 0.0]
    summary_rows = [
        {"metric": "status", "value": "SKIPPED"},
        {"metric": "planned_intervention_rows", "value": len(configs)},
        {"metric": "no_op_config_count", "value": len(no_op_configs)},
        {"metric": "no_op_change_rate", "value": None},
        {"metric": "random_direction_change_rate", "value": None},
        {"metric": "stress_pc1_change_rate", "value": None},
        {"metric": "preserve_pc1_change_rate", "value": None},
        {"metric": "intervention_sensitivity", "value": None},
        {"metric": "mean_relative_norm_change", "value": None},
        {"metric": "max_relative_norm_change", "value": None},
    ]
    warnings = ["No concrete S3E intervention hook was found; hook execution skipped."]
    status = "SKIPPED"
    if not dry_run:
        write_jsonl(output_dir / "intervention_sanity_raw.jsonl", raw_rows)
        write_csv(output_dir / "intervention_sanity_summary.csv", summary_rows)
        write_intervention_report(output_dir / "intervention_sanity_report.md", summary_rows, status, warnings)
    return InterventionResult(status, raw_rows, summary_rows, warnings)


def write_intervention_report(path: Path, summary_rows: list[dict[str, Any]], status: str, warnings: list[str]) -> None:
    lines = ["# Intervention Sanity Report", "", f"- status: `{status}`", "", "| metric | value |", "| --- | --- |"]
    for row in summary_rows:
        lines.append(f"| {row['metric']} | {row['value']} |")
    lines.extend(["", "## Warnings", ""])
    lines.extend(f"- {warning}" for warning in warnings) if warnings else lines.append("- none")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_combined_report(path: Path, checks: list[CheckResult], recommendation: str) -> None:
    lines = [
        "# E0 S3E Sanity Check Report",
        "",
        "S3E is an evaluation-driven analysis framework for systematically studying hidden internal instability in vision-language models under structured semantic stress.",
        "",
        "## Overview",
        "",
        "| Check | Status | Key metric | Notes |",
        "| --- | --- | --- | --- |",
    ]
    for check in checks:
        lines.append(f"| {check.name} | {check.status} | {check.key_metric} | {check.notes} |")
    section_names = [
        "Data sanity",
        "Behavior prompt sanity",
        "A/B position bias",
        "Image dependence",
        "Preserve control sanity",
        "Latent extraction sanity",
        "Latent metric sanity",
        "Intervention hook sanity",
        "Warnings and recommended fixes",
        "Recommended next experiment",
    ]
    for name in section_names:
        lines.extend(["", f"## {name}", ""])
        if name == "Recommended next experiment":
            lines.append(recommendation)
        elif name == "Warnings and recommended fixes":
            warning_checks = [check for check in checks if check.status in {"PASS_WITH_WARNINGS", "FAIL"}]
            if warning_checks:
                lines.extend(f"- {check.name}: {check.notes}" for check in warning_checks)
            else:
                lines.append("- none")
        else:
            match = next((check for check in checks if check.name.lower().startswith(name.lower().split()[0])), None)
            lines.append(match.notes if match else "See the section-specific report files.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_suite(config_path: Path, *, overwrite: bool = False, dry_run: bool = False, skip_model: bool = False, skip_data: bool = False, skip_behavior: bool = False, skip_latent: bool = False, skip_intervention: bool = False) -> dict[str, Any]:
    config = read_config(config_path)
    output_dir = Path(config.get("output_dir", "outputs/s3e_sanity"))
    overwrite = overwrite or as_bool(config.get("overwrite", False))
    paths = output_paths(output_dir)
    ensure_writable(paths, overwrite, dry_run)
    subset_path = Path(config.get("subset_path", "data/s3e/semanticstress_benchmark/s3e_stratified_subset_seed42.jsonl"))
    if not subset_path.exists():
        raise FileNotFoundError(f"Fixed stratified subset not found: {subset_path}")
    records = attach_resolved_image_paths(load_jsonl(subset_path), config)
    if not dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)

    model = None
    model_name = "skipped"
    model_preflight = {"status": "SKIPPED", "error": "model skipped"}
    if not skip_model and not (skip_behavior and skip_latent):
        model = resolve_model(config.get("model", {}))
        model_name = getattr(model, "name", str(config.get("model", {}).get("model_name_or_path", "anchor")))
        model_preflight = run_model_preflight(model, output_dir, dry_run)
    checks: list[CheckResult] = []

    data_result = None
    if skip_data or not as_bool(config.get("data_sanity", {}).get("enabled", True)):
        checks.append(CheckResult("Data sanity", "SKIPPED", "", "Skipped by CLI/config."))
    else:
        data_result = run_data_sanity(records, config, output_dir, dry_run)
        valid = next((row["value"] for row in data_result.summary_rows if row["metric"] == "valid_records"), 0)
        checks.append(CheckResult("Data sanity", data_result.status, f"{valid}/{len(records)} valid", "; ".join(data_result.warnings) or "No warnings."))

    behavior_result = None
    if skip_behavior or not as_bool(config.get("behavior_sanity", {}).get("enabled", True)):
        checks.append(CheckResult("Behavior prompt sanity", "SKIPPED", "", "Skipped by CLI/config."))
    elif not skip_model and model_preflight.get("status") == "FAIL":
        behavior_result = write_behavior_model_preflight_failure(records, config, output_dir, dry_run, model_preflight)
        checks.append(CheckResult("Behavior prompt sanity", "FAIL", "model preflight failed", behavior_result.warnings[0]))
        checks.append(CheckResult("A/B position bias", "SKIPPED", "", "Model preflight failed."))
        checks.append(CheckResult("Image dependence", "SKIPPED", "", "Model preflight failed."))
        checks.append(CheckResult("Preserve control sanity", "SKIPPED", "", "Model preflight failed."))
    else:
        behavior_result = run_behavior_sanity(records, model, config, output_dir, dry_run, skip_model)
        metrics = {row["metric"]: row["value"] for row in behavior_result.summary_rows}
        checks.append(CheckResult("Behavior prompt sanity", behavior_result.status, f"orig={metrics.get('original_accuracy')} swap={metrics.get('swapped_accuracy')}", "; ".join(behavior_result.warnings) or "See behavior report."))
        checks.append(CheckResult("A/B position bias", behavior_result.status, f"A={metrics.get('A_preference_rate')} B={metrics.get('B_preference_rate')}", "Position-bias diagnostic."))
        checks.append(CheckResult("Image dependence", behavior_result.status, f"gap={metrics.get('image_dependence_gap')} shuffle_gap={metrics.get('shuffle_dependence_gap')}", "Image-dependence diagnostic."))
        checks.append(CheckResult("Preserve control sanity", behavior_result.status, f"A={metrics.get('preserve_A_preference_rate')} B={metrics.get('preserve_B_preference_rate')}", "Not interpreted as stress accuracy."))

    latent_result = None
    if skip_latent or not as_bool(config.get("latent_sanity", {}).get("enabled", True)):
        checks.append(CheckResult("Latent extraction sanity", "SKIPPED", "", "Skipped by CLI/config."))
        checks.append(CheckResult("Latent metric sanity", "SKIPPED", "", "Skipped by CLI/config."))
    elif not skip_model and model_preflight.get("status") == "FAIL":
        latent_result = write_latent_model_preflight_failure(records, config, output_dir, dry_run, model_preflight)
        checks.append(CheckResult("Latent extraction sanity", "FAIL", "model preflight failed", latent_result.warnings[0]))
        checks.append(CheckResult("Latent metric sanity", "SKIPPED", "", "Model preflight failed."))
    else:
        latent_result = run_latent_sanity(records, model, config, output_dir, dry_run, skip_model)
        checks.append(CheckResult("Latent extraction sanity", latent_result.status, f"failures={len(latent_result.failure_rows)}", "; ".join(latent_result.warnings) or "See latent report."))
        checks.append(CheckResult("Latent metric sanity", latent_result.status, f"rows={len(latent_result.metric_rows)}", "PC1/PR/K90 summaries computed when latent extraction ran."))

    intervention_result = None
    if skip_intervention or not as_bool(config.get("intervention_sanity", {}).get("enabled", True)):
        checks.append(CheckResult("Intervention hook sanity", "SKIPPED", "", "Skipped by CLI/config."))
    else:
        intervention_result = run_intervention_sanity(records, config, output_dir, dry_run, skip_model)
        checks.append(CheckResult("Intervention hook sanity", intervention_result.status, f"planned={len(intervention_result.raw_rows)}", "; ".join(intervention_result.warnings)))

    severe = any(check.status == "FAIL" for check in checks)
    behavior_ok = behavior_result is not None and behavior_result.status in {"PASS", "PASS_WITH_WARNINGS"}
    latent_ok = latent_result is not None and latent_result.status in {"PASS", "PASS_WITH_WARNINGS"}
    intervention_ok = intervention_result is not None and intervention_result.status in {"PASS", "PASS_WITH_WARNINGS"}
    if severe:
        recommendation = "Do not proceed to main S3E experiments until FAIL checks are fixed."
    elif behavior_ok and latent_ok and intervention_ok:
        recommendation = "Safe to proceed to behavior baseline, anchor latent extraction, behavior-latent decoupling, and intervention pilot."
    elif behavior_ok and latent_ok:
        recommendation = "Safe to proceed to behavior baseline, anchor latent extraction, and behavior-latent decoupling; intervention pilot needs hook implementation."
    else:
        recommendation = "Run skipped model-dependent checks before proceeding beyond data sanity."
    if not dry_run:
        write_combined_report(output_dir / "s3e_sanity_check_report.md", checks, recommendation)
    return {
        "config": config,
        "records": records,
        "model_name": model_name,
        "model_preflight": model_preflight,
        "output_dir": output_dir,
        "checks": checks,
        "data": data_result,
        "behavior": behavior_result,
        "latent": latent_result,
        "intervention": intervention_result,
        "recommendation": recommendation,
    }


def print_final_summary(result: dict[str, Any], command: str) -> None:
    behavior = result.get("behavior")
    latent = result.get("latent")
    intervention = result.get("intervention")
    metrics = {row["metric"]: row["value"] for row in behavior.summary_rows} if behavior else {}
    top_behavior_errors = _top_execution_errors(behavior.raw_rows, limit=1) if behavior else []
    top_latent_errors = Counter(
        str(row.get("error") or "<missing>")
        for row in latent.failure_rows
    ).most_common(1) if latent else []
    print("E0 S3E Sanity Check Suite complete.")
    print(f"Command used: {command}")
    print(f"Anchor model used: {result['model_name']}")
    print(f"Model preflight status: {result.get('model_preflight', {}).get('status')}")
    print(f"Number of samples checked: {len(result['records'])}")
    print(f"Output directory: {result['output_dir']}")
    print(f"Data sanity status: {next((c.status for c in result['checks'] if c.name == 'Data sanity'), 'SKIPPED')}")
    print(f"Original vs swapped behavior accuracy: {metrics.get('original_accuracy')} / {metrics.get('swapped_accuracy')}")
    print(f"A/B preference rate: {metrics.get('A_preference_rate')} / {metrics.get('B_preference_rate')}")
    print(f"Invalid output rate: {metrics.get('invalid_rate')}")
    print(f"Model/image error rate: {metrics.get('model_error_rate')}")
    if top_behavior_errors:
        error, count = top_behavior_errors[0]
        print(f"Top behavior execution error ({count} rows): {error}")
    print(f"Image+text vs text-only result: gap={metrics.get('image_dependence_gap')}")
    print(f"Image+text vs image-shuffled result: gap={metrics.get('shuffle_dependence_gap')}")
    print(f"Latent extraction status: {latent.status if latent else 'SKIPPED'}")
    if top_latent_errors:
        error, count = top_latent_errors[0]
        print(f"Top latent extraction error ({count} rows): {error}")
    print(f"Intervention no-op status: {intervention.status if intervention else 'SKIPPED'}")
    print(f"Recommended next experiment: {result['recommendation']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run E0: S3E Sanity Check Suite")
    parser.add_argument("--config", required=True, help="Path to sanity-check YAML config.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing outputs.")
    parser.add_argument("--dry-run", action="store_true", help="Validate and summarize without writing files.")
    parser.add_argument("--skip-model", action="store_true", help="Skip model-dependent checks.")
    parser.add_argument("--skip-data", action="store_true", help="Skip data sanity checks.")
    parser.add_argument("--skip-behavior", action="store_true", help="Skip behavior sanity checks.")
    parser.add_argument("--skip-latent", action="store_true", help="Skip latent sanity checks.")
    parser.add_argument("--skip-intervention", action="store_true", help="Skip intervention sanity checks.")
    args = parser.parse_args(argv)
    result = run_suite(
        Path(args.config),
        overwrite=args.overwrite,
        dry_run=args.dry_run,
        skip_model=args.skip_model,
        skip_data=args.skip_data,
        skip_behavior=args.skip_behavior,
        skip_latent=args.skip_latent,
        skip_intervention=args.skip_intervention,
    )
    command = "python scripts/run_s3e_sanity_checks.py --config " + args.config
    if args.overwrite:
        command += " --overwrite"
    if args.dry_run:
        command += " --dry-run"
    if args.skip_model:
        command += " --skip-model"
    print_final_summary(result, command)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
