#!/usr/bin/env python3
"""Collect an anonymized software/accelerator manifest without host identifiers."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path


PACKAGES = (
    "torch",
    "torchvision",
    "transformers",
    "accelerate",
    "datasets",
    "huggingface-hub",
    "numpy",
    "scipy",
    "scikit-learn",
    "Pillow",
)


def package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for package in PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def nvidia_driver() -> str | None:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return None
    values = sorted({line.strip() for line in result.stdout.splitlines() if line.strip()})
    return ",".join(values) if values else None


def torch_runtime() -> dict[str, object]:
    try:
        import torch
    except Exception as error:  # pragma: no cover - depends on target runtime
        return {"available": False, "import_error": type(error).__name__}
    gpu_rows = []
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            gpu_rows.append(
                {
                    "index": index,
                    "name": properties.name,
                    "memory_gib": round(properties.total_memory / 1024**3, 2),
                    "compute_capability": f"{properties.major}.{properties.minor}",
                }
            )
    return {
        "available": True,
        "version": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "cuda_available": torch.cuda.is_available(),
        "gpus": gpu_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--label",
        required=True,
        help="Anonymous runtime label, e.g. gpu_runtime_a",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = {
        "label": args.label,
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "packages": package_versions(),
        "torch_runtime": torch_runtime(),
        "nvidia_driver": nvidia_driver(),
        "privacy_note": "Hostname, username, environment paths, and job IDs are intentionally omitted.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))
    print(f"Runtime manifest written to {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
