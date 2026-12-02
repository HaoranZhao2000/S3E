#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


EXPECTED = {
    ("sugarcrepe", "qwen3vl_4b"): 0.02115,
    ("sugarcrepe", "qwen3vl_8b"): 0.02362,
    ("sugarcrepe", "gemma3_4b"): 0.00224,
    ("winoground", "qwen3vl_8b"): 0.02774,
    ("sugarcrepe", "internvl3_8b"): 0.00987,
}

BANDS = {
    "qwen3vl_4b": "18_35",
    "qwen3vl_8b": "18_35",
    "gemma3_4b": "17_33",
    "internvl3_8b": "14_27",
}


def structural(root: Path, dataset: str, model: str) -> tuple[float, int]:
    path = (
        root
        / "outputs/paper"
        / dataset
        / "models"
        / model
        / f"preserve_anchor_tophalf_{BANDS[model]}"
        / "preserve_anchor_layer_mean_item_scores.csv"
    )
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    values = np.asarray(
        [float(row["preserve_anchor_delta_paired_mean"]) for row in rows],
        dtype=np.float64,
    )
    return float(values.mean()), len(values)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--require-all", action="store_true")
    parser.add_argument(
        "--tolerance",
        type=float,
        default=2.5e-4,
        help=(
            "absolute tolerance for structural means (default: 0.00025; "
            "allows small supported-runtime cohort differences)"
        ),
    )
    args = parser.parse_args()
    root = args.root.resolve()
    missing = []
    failed = []

    for key, expected in EXPECTED.items():
        try:
            value, count = structural(root, *key)
        except FileNotFoundError:
            missing.append("/".join(key))
            continue
        delta = abs(value - expected)
        state = "PASS" if delta <= args.tolerance else "FAIL"
        print(f"{state} structural {key[0]} {key[1]} n={count} value={value:.8f}")
        if state == "FAIL":
            failed.append("/".join(key))

    for model in ("qwen3vl_8b", "internvl3_8b"):
        path = (
            root
            / "outputs/paper/sugarcrepe/models"
            / model
            / "e5_heldout_order_direction_audit"
            / model
            / "paired_residual_mean_aware_image_id_energy_matched"
            / "heldout_strict_decision.json"
        )
        if path.is_file():
            status = json.loads(path.read_text(encoding="utf-8"))["status"]
            print(f"{'PASS' if status == 'PASS' else 'FAIL'} heldout {model} status={status}")
            if status != "PASS":
                failed.append(f"heldout/{model}")
        else:
            missing.append(f"heldout/{model}")

    if missing:
        print("missing:", ", ".join(missing))
    if failed or (args.require_all and missing):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
