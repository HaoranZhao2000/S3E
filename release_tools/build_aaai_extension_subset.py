#!/usr/bin/env python3
"""Build audited SugarCrepe subsets for the AAAI control extensions.

The builder is intentionally model-free.  It keeps only source items that are
strict-correct in the existing E1 behavior run, then creates one of three
deterministic variants:

``same_image_human``
    Replace the legacy lexical-control slot with a distinct human positive
    caption attached to the same public image.  This is a same-image
    human-positive control, not a paraphrase and not the legacy lexical control.
``shuffled_image``
    Keep every caption fixed but replace the image with a deterministic
    derangement of public images.
``blank_image``
    Keep every caption fixed but replace the image with a neutral gray image.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


MODES = ("same_image_human", "shuffled_image", "blank_image")
ORIGINAL_CONDITION = "positive_vs_stress_original"
SWAPPED_CONDITION = "positive_vs_stress_swapped"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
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
                raise ValueError(f"Expected an object at {path}:{line_number}")
            rows.append(row)
    return rows


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def stable_digest(seed: int, *parts: Any) -> str:
    payload = "\x1f".join([str(seed), *(str(part) for part in parts)])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def normalize_caption(value: Any) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(value or "").lower()))


def word_count(value: Any) -> int:
    return len(re.findall(r"\b\w+\b", str(value or ""), flags=re.UNICODE))


def strict_correct_ids(behavior_rows: list[dict[str, Any]]) -> set[str]:
    by_id: dict[str, dict[str, bool]] = defaultdict(dict)
    for row in behavior_rows:
        condition = str(row.get("condition_name") or "")
        if condition in {ORIGINAL_CONDITION, SWAPPED_CONDITION}:
            by_id[str(row.get("subset_id") or "")][condition] = row.get("is_correct") is True
    return {
        subset_id
        for subset_id, conditions in by_id.items()
        if subset_id
        and conditions.get(ORIGINAL_CONDITION) is True
        and conditions.get(SWAPPED_CONDITION) is True
    }


def copied_metadata(row: dict[str, Any], mode: str) -> dict[str, Any]:
    metadata = dict(row.get("metadata") or {})
    metadata.update(
        {
            "aaai_extension_mode": mode,
            "aaai_extension_version": "public_controls_v1",
            "aaai_extension_deterministic": True,
        }
    )
    return metadata


def same_image_candidates(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        image_id = str(row.get("image_id") or row.get("image_path") or "")
        if image_id and str(row.get("positive_caption") or "").strip():
            by_image[image_id].append(row)
    return by_image


def build_same_image_human(
    records: list[dict[str, Any]],
    strict_ids: set[str],
    *,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_image = same_image_candidates(records)
    output: list[dict[str, Any]] = []
    no_candidate: list[str] = []
    for row in records:
        subset_id = str(row.get("subset_id") or "")
        if subset_id not in strict_ids:
            continue
        image_id = str(row.get("image_id") or row.get("image_path") or "")
        positive = str(row.get("positive_caption") or "").strip()
        normalized_positive = normalize_caption(positive)
        candidates = [
            candidate
            for candidate in by_image.get(image_id, [])
            if str(candidate.get("subset_id") or "") != subset_id
            and normalize_caption(candidate.get("positive_caption")) != normalized_positive
        ]
        if not candidates:
            no_candidate.append(subset_id)
            continue
        target_length = word_count(row.get("stress_caption"))
        candidates.sort(
            key=lambda candidate: (
                abs(word_count(candidate.get("positive_caption")) - target_length),
                stable_digest(seed, subset_id, candidate.get("subset_id")),
            )
        )
        selected = candidates[0]
        selected_caption = str(selected["positive_caption"]).strip()
        derived = dict(row)
        derived["lexical_control_caption"] = selected_caption
        control_available = dict(derived.get("control_available") or {})
        control_available["lexical"] = True
        derived["control_available"] = control_available
        metadata = copied_metadata(row, "same_image_human")
        metadata.update(
            {
                "control_role": "same_image_human_positive",
                "control_is_paraphrase": False,
                "control_is_legacy_lexical": False,
                "control_source_subset_id": selected.get("subset_id"),
                "control_source_original_sample_id": selected.get("original_sample_id"),
                "control_source_image_id": selected.get("image_id"),
                "positive_word_count": word_count(positive),
                "stress_word_count": target_length,
                "same_image_human_word_count": word_count(selected_caption),
            }
        )
        derived["metadata"] = metadata
        output.append(derived)
    audit = {
        "mode": "same_image_human",
        "strict_input_items": len(strict_ids),
        "output_items": len(output),
        "excluded_without_distinct_same_image_caption": len(no_candidate),
        "excluded_subset_ids_preview": no_candidate[:20],
        "unique_output_images": len({str(row.get("image_id")) for row in output}),
        "all_controls_distinct_from_positive": all(
            normalize_caption(row.get("lexical_control_caption"))
            != normalize_caption(row.get("positive_caption"))
            for row in output
        ),
        "all_controls_from_same_image": all(
            str((row.get("metadata") or {}).get("control_source_image_id"))
            == str(row.get("image_id"))
            for row in output
        ),
        "definition_warning": (
            "The lexical-control slot is repurposed as a distinct same-image "
            "human-positive caption. It is not a paraphrase or lexical control."
        ),
    }
    return output, audit


def image_catalog(records: list[dict[str, Any]]) -> list[tuple[str, str]]:
    by_image: dict[str, str] = {}
    for row in records:
        image_id = str(row.get("image_id") or row.get("image_path") or "")
        image_path = str(row.get("image_path") or "")
        if image_id and image_path:
            prior = by_image.setdefault(image_id, image_path)
            if prior != image_path:
                raise ValueError(f"Image id {image_id!r} maps to multiple paths")
    return sorted(by_image.items())


def build_shuffled_image(
    records: list[dict[str, Any]],
    strict_ids: set[str],
    *,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    catalog = image_catalog(records)
    if len(catalog) < 2:
        raise ValueError("Need at least two unique images for shuffled_image")
    ordered = sorted(catalog, key=lambda item: stable_digest(seed, item[0]))
    shuffled_by_id = {
        image_id: ordered[(index + 1) % len(ordered)]
        for index, (image_id, _) in enumerate(ordered)
    }
    output: list[dict[str, Any]] = []
    for row in records:
        subset_id = str(row.get("subset_id") or "")
        if subset_id not in strict_ids:
            continue
        original_id = str(row.get("image_id") or row.get("image_path") or "")
        shuffled_id, shuffled_path = shuffled_by_id[original_id]
        derived = dict(row)
        derived["image_id"] = shuffled_id
        derived["image_path"] = shuffled_path
        metadata = copied_metadata(row, "shuffled_image")
        metadata.update(
            {
                "image_control_role": "deterministic_mismatched_public_image",
                "original_image_id": original_id,
                "original_image_path": row.get("image_path"),
                "replacement_image_id": shuffled_id,
                "replacement_image_path": shuffled_path,
                "captions_unchanged": True,
            }
        )
        derived["metadata"] = metadata
        output.append(derived)
    audit = {
        "mode": "shuffled_image",
        "strict_input_items": len(strict_ids),
        "output_items": len(output),
        "unique_source_images": len(catalog),
        "unique_replacement_images": len({str(row.get("image_id")) for row in output}),
        "derangement_has_no_fixed_points": all(
            str((row.get("metadata") or {}).get("original_image_id"))
            != str(row.get("image_id"))
            for row in output
        ),
        "captions_unchanged": True,
    }
    return output, audit


def ensure_blank_image(path: Path, size: int) -> None:
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Pillow is required to build the blank image control") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (size, size), color=(127, 127, 127))
    image.save(path)


def build_blank_image(
    records: list[dict[str, Any]],
    strict_ids: set[str],
    *,
    blank_image_path: Path,
    blank_size: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ensure_blank_image(blank_image_path, blank_size)
    output: list[dict[str, Any]] = []
    for row in records:
        subset_id = str(row.get("subset_id") or "")
        if subset_id not in strict_ids:
            continue
        derived = dict(row)
        derived["image_id"] = f"neutral_gray_{blank_size}"
        derived["image_path"] = str(blank_image_path.resolve())
        metadata = copied_metadata(row, "blank_image")
        metadata.update(
            {
                "image_control_role": "neutral_gray_blank",
                "original_image_id": row.get("image_id"),
                "original_image_path": row.get("image_path"),
                "blank_image_path": str(blank_image_path.resolve()),
                "blank_image_size": blank_size,
                "captions_unchanged": True,
            }
        )
        derived["metadata"] = metadata
        output.append(derived)
    audit = {
        "mode": "blank_image",
        "strict_input_items": len(strict_ids),
        "output_items": len(output),
        "blank_image_path": str(blank_image_path.resolve()),
        "blank_image_size": blank_size,
        "blank_image_exists": blank_image_path.exists(),
        "captions_unchanged": True,
    }
    return output, audit


def write_audit(audit_path: Path, audit: dict[str, Any], output_rows: list[dict[str, Any]]) -> None:
    stress_counts = Counter(str(row.get("stress_type") or "unknown") for row in output_rows)
    audit = {
        **audit,
        "stress_type_counts": dict(sorted(stress_counts.items())),
        "subset_ids_unique": len({str(row.get("subset_id")) for row in output_rows})
        == len(output_rows),
    }
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report_path = audit_path.with_suffix(".md")
    lines = [
        "# AAAI Public-Control Subset Audit",
        "",
        f"- mode: `{audit['mode']}`",
        f"- strict E1 input items: `{audit['strict_input_items']}`",
        f"- output items: `{audit['output_items']}`",
        f"- subset ids unique: `{audit['subset_ids_unique']}`",
        f"- stress types: `{audit['stress_type_counts']}`",
    ]
    if audit.get("definition_warning"):
        lines.extend(["", f"> **Definition warning:** {audit['definition_warning']}"])
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--behavior-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--blank-image-path", type=Path)
    parser.add_argument("--blank-size", type=int, default=336)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = read_jsonl(args.input)
    behavior_rows = read_jsonl(args.behavior_path)
    strict_ids = strict_correct_ids(behavior_rows)
    subset_ids = {str(row.get("subset_id") or "") for row in records}
    strict_ids &= subset_ids
    if not strict_ids:
        raise ValueError("No strict-correct subset ids overlap the public subset")

    if args.mode == "same_image_human":
        output_rows, audit = build_same_image_human(records, strict_ids, seed=args.seed)
    elif args.mode == "shuffled_image":
        output_rows, audit = build_shuffled_image(records, strict_ids, seed=args.seed)
    else:
        if args.blank_image_path is None:
            raise ValueError("--blank-image-path is required for blank_image")
        output_rows, audit = build_blank_image(
            records,
            strict_ids,
            blank_image_path=args.blank_image_path,
            blank_size=args.blank_size,
        )
    if not output_rows:
        raise ValueError(f"Mode {args.mode} produced no rows")
    write_jsonl(args.output, output_rows)
    audit_path = args.audit_output or args.output.with_suffix(".audit.json")
    write_audit(audit_path, audit, output_rows)
    print("AAAI public-control subset complete.")
    print(f"- mode: {args.mode}")
    print(f"- strict E1 items: {len(strict_ids)}")
    print(f"- output items: {len(output_rows)}")
    print(f"- subset: {args.output.resolve()}")
    print(f"- audit: {audit_path.resolve()}")


if __name__ == "__main__":
    main()
