#!/usr/bin/env python3
from __future__ import annotations

import argparse
import io
import json
import shutil
from pathlib import Path


WINOGROUND_REVISION = "b400e173549071916ad1b3d449293bc8d8b4b763"


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def copy_sugarcrepe(root: Path, coco_root: Path) -> int:
    manifest = (
        root
        / "data/s3e/aaai_public/frozen_by_dataset/sugarcrepe"
        / "s3e_aaai_sugarcrepe_seed42.jsonl"
    )
    records = read_jsonl(manifest)
    target_root = root / "data/s3e/aaai_public/semantic_stress_pool_images/sugarcrepe"
    target_root.mkdir(parents=True, exist_ok=True)
    names = sorted({Path(row["image_path"]).name for row in records})
    missing = [name for name in names if not (coco_root / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} COCO images are missing under {coco_root}; first: {missing[0]}"
        )
    for name in names:
        target = target_root / name
        if not target.is_file():
            shutil.copy2(coco_root / name, target)
    return len(names)


def as_image(value):
    from PIL import Image

    if hasattr(value, "save"):
        return value
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            return Image.open(io.BytesIO(value["bytes"]))
        if value.get("path"):
            return Image.open(value["path"])
    raise TypeError(f"Unsupported image value: {type(value)!r}")


def materialize_winoground(root: Path, token: str | None) -> int:
    from datasets import load_dataset

    dataset = load_dataset(
        "facebook/winoground",
        split="test",
        revision=WINOGROUND_REVISION,
        token=token,
    )
    target_root = root / "data/s3e/aaai_public/semantic_stress_pool_images/winoground"
    target_root.mkdir(parents=True, exist_ok=True)
    written = 0
    for pair_id, row in enumerate(dataset):
        for index in (0, 1):
            target = target_root / f"ex_{pair_id}_img_{index}.png"
            if not target.is_file():
                as_image(row[f"image_{index}"]).convert("RGB").save(target)
            written += 1
    return written


def verify(root: Path, dataset: str) -> tuple[int, int]:
    manifest = (
        root
        / "data/s3e/aaai_public/frozen_by_dataset"
        / dataset
        / f"s3e_aaai_{dataset}_seed42.jsonl"
    )
    records = read_jsonl(manifest)
    missing = [row["image_path"] for row in records if not (root / row["image_path"]).is_file()]
    return len(records), len(missing)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--coco-val2017", type=Path)
    parser.add_argument("--hf-token")
    parser.add_argument("--skip-sugarcrepe", action="store_true")
    parser.add_argument("--skip-winoground", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()

    if not args.check_only:
        if not args.skip_sugarcrepe:
            if args.coco_val2017 is None:
                raise ValueError("--coco-val2017 is required for SugarCrepe")
            print(f"SugarCrepe images: {copy_sugarcrepe(root, args.coco_val2017.resolve())}")
        if not args.skip_winoground:
            print(f"Winoground images: {materialize_winoground(root, args.hf_token)}")

    selected = []
    if not args.skip_sugarcrepe:
        selected.append("sugarcrepe")
    if not args.skip_winoground:
        selected.append("winoground")
    missing_total = 0
    for dataset in selected:
        records, missing = verify(root, dataset)
        missing_total += missing
        print(f"{dataset}: records={records}, missing_images={missing}")
    if missing_total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
