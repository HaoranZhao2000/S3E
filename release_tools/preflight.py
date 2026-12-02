#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--dataset", choices=["sugarcrepe", "winoground"], required=True)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = (
        root
        / "data/s3e/aaai_public/frozen_by_dataset"
        / args.dataset
        / f"s3e_aaai_{args.dataset}_seed42.jsonl"
    )
    records = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    expected = {"sugarcrepe": 7511, "winoground": 800}[args.dataset]
    if len(records) != expected:
        raise ValueError(f"{manifest}: expected {expected} rows, found {len(records)}")
    missing = [row["image_path"] for row in records if not (root / row["image_path"]).is_file()]
    if missing:
        raise SystemExit(
            "PREFLIGHT FAILED: "
            f"{len(missing)} {args.dataset} images are missing; first: {missing[0]}. "
            "Run release_tools/prepare_images.py before launching an experiment."
        )

    import torch

    if args.gpu and not torch.cuda.is_available():
        raise SystemExit(
            "PREFLIGHT FAILED: CUDA is not available. "
            "Run the model pipeline on a CUDA worker or omit --gpu for CPU-only checks."
        )
    packages = [
        "torch",
        "torchvision",
        "transformers",
        "accelerate",
        "datasets",
        "numpy",
        "scipy",
        "scikit-learn",
        "PyYAML",
    ]
    print(f"dataset={args.dataset} records={len(records)} images=ok")
    print(f"cuda={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"gpu={torch.cuda.get_device_name(0)}")
    missing_packages = []
    for package in packages:
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            version = "MISSING"
            missing_packages.append(package)
        print(f"{package}={version}")
    if missing_packages:
        raise SystemExit(
            "PREFLIGHT FAILED: missing required packages: "
            + ", ".join(missing_packages)
            + ". Install requirements.txt before launching an experiment."
        )


if __name__ == "__main__":
    main()
