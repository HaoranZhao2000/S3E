#!/usr/bin/env python3
"""Build the supplementary fixed-band layerwise audit figure and summary."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = ROOT / "expected_results" / "paper" / "structural"
FIGURE_ROOT = ROOT / "outputs" / "figures"

RUNS = [
    ("qwen3vl_4b_sugarcrepe", "SugarCrepe / Qwen3-VL-4B"),
    ("qwen3vl_8b_sugarcrepe", "SugarCrepe / Qwen3-VL-8B"),
    ("internvl3_8b_sugarcrepe", "SugarCrepe / InternVL3-8B"),
    ("gemma3_4b_sugarcrepe", "SugarCrepe / Gemma-3-4B"),
    ("qwen3vl_8b_winoground", "Winoground / Qwen3-VL-8B"),
]


def load_overall_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if row["scope"] == "overall" and row["group"] == "overall"
        ]
    if not rows:
        raise ValueError(f"No overall rows in {path}")
    return sorted(rows, key=lambda row: int(row["layer_id"]))


def numeric(rows: list[dict[str, str]], key: str) -> np.ndarray:
    return np.asarray([float(row[key]) for row in rows], dtype=np.float64)


def main() -> None:
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.2,
            "axes.titlesize": 9.1,
            "axes.labelsize": 8.2,
            "legend.fontsize": 7.5,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(7.05, 4.35), constrained_layout=True)
    axes_flat = axes.reshape(-1)
    audit_rows: list[dict[str, object]] = []

    for ax, (directory, label) in zip(axes_flat, RUNS):
        rows = load_overall_rows(DATA_ROOT / directory / "preserve_anchor_summary.csv")
        layers = np.asarray([int(row["layer_id"]) for row in rows])
        original = numeric(rows, "mean_preserve_anchor_delta_original")
        swapped = numeric(rows, "mean_preserve_anchor_delta_swapped")
        balanced = numeric(rows, "mean_preserve_anchor_delta_paired")
        ci_low = numeric(rows, "ci_low_95_paired_mean")
        ci_high = numeric(rows, "ci_high_95_paired_mean")

        ax.axhline(0.0, color="#8b8b8b", linewidth=0.8, linestyle=":")
        ax.plot(layers, original, color="#4878a8", linewidth=1.15, marker="o", markersize=2.0, label="original")
        ax.plot(layers, swapped, color="#c44e52", linewidth=1.15, marker="s", markersize=2.0, label="swapped")
        ax.plot(layers, balanced, color="#222222", linewidth=1.55, label="balanced")
        ax.fill_between(layers, ci_low, ci_high, color="#222222", alpha=0.13, linewidth=0)
        ax.set_title(label)
        ax.set_xlabel("Decoder layer")
        ax.set_ylabel("Preserve-anchored displacement")
        ax.margins(x=0.03)

        audit_rows.append(
            {
                "run": directory,
                "label": label,
                "layer_start": int(layers.min()),
                "layer_end": int(layers.max()),
                "n_layers": len(layers),
                "n_balanced_layers_ci_above_zero": int(np.sum(ci_low > 0)),
                "n_original_layers_mean_above_zero": int(np.sum(original > 0)),
                "n_swapped_layers_mean_above_zero": int(np.sum(swapped > 0)),
                "min_balanced_mean": float(balanced.min()),
                "min_balanced_ci_low": float(ci_low.min()),
                "max_balanced_mean": float(balanced.max()),
                "max_balanced_ci_high": float(ci_high.max()),
            }
        )

    legend_ax = axes_flat[-1]
    legend_ax.axis("off")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    legend_ax.legend(handles, labels, loc="center", frameon=False, ncol=1)
    legend_ax.text(
        0.5,
        0.26,
        "Black ribbons: paired-bootstrap 95% CI\nfor the order-balanced mean.",
        ha="center",
        va="center",
        color="#444444",
        transform=legend_ax.transAxes,
    )

    figure_pdf = FIGURE_ROOT / "layerwise_fixed_band_audit.pdf"
    figure_png = FIGURE_ROOT / "layerwise_fixed_band_audit.png"
    fig.savefig(figure_pdf, bbox_inches="tight")
    fig.savefig(figure_png, dpi=220, bbox_inches="tight")
    plt.close(fig)

    summary_path = FIGURE_ROOT / "layerwise_audit_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(audit_rows[0]))
        writer.writeheader()
        writer.writerows(audit_rows)

    print(f"Wrote {figure_pdf}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
