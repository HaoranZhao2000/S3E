#!/usr/bin/env python3
"""Render the main-paper local-readout residualization figure."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


MODEL_SPECS = (
    ("qwen3vl_8b", "Qwen3-VL-8B", 0.9982494445456612),
    ("internvl3_8b", "InternVL3-8B", 0.9957249166815711),
)
DIRECTIONS = (
    ("stress_pc1", "Paired residual"),
    ("stress_orthogonal_local_readout", "Readout-orthogonal"),
)
ORDER_STYLE = {
    "original": {"color": "#2368a2", "marker": "o", "label": "Original"},
    "swapped": {"color": "#c51b32", "marker": "s", "label": "Swapped"},
}


def read_rows(path: Path) -> dict[tuple[str, str], dict[str, float]]:
    output: dict[tuple[str, str], dict[str, float]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["direction_type"], row["order"])
            output[key] = {
                "mean": float(row["mean_margin_damage"]),
                "low": float(row["ci_low_95_cluster"]),
                "high": float(row["ci_high_95_cluster"]),
            }
    return output


def render(data_root: Path, output: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.2,
            "axes.titlesize": 8.0,
            "axes.labelsize": 8.4,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(2, 1, figsize=(3.28, 2.82), constrained_layout=False)
    offsets = {"original": 0.12, "swapped": -0.12}
    y_base = {direction: 1 - index for index, (direction, _) in enumerate(DIRECTIONS)}

    for axis, (model_dir, model_label, retained_norm) in zip(
        axes, MODEL_SPECS, strict=True
    ):
        rows = read_rows(
            data_root / model_dir / "local_readout_orthogonal_effects.csv"
        )
        axis.axvline(0, color="#4a4a4a", linewidth=0.8, zorder=0)
        axis.grid(axis="x", color="#dbe3ea", linewidth=0.7, zorder=0)
        for order, style in ORDER_STYLE.items():
            for direction, _ in DIRECTIONS:
                value = rows[(direction, order)]
                y = y_base[direction] + offsets[order]
                axis.errorbar(
                    value["mean"],
                    y,
                    xerr=[
                        [value["mean"] - value["low"]],
                        [value["high"] - value["mean"]],
                    ],
                    fmt=style["marker"],
                    color=style["color"],
                    markerfacecolor=style["color"],
                    markeredgecolor="white",
                    markeredgewidth=0.45,
                    markersize=5.3,
                    elinewidth=1.25,
                    capsize=2.0,
                    zorder=3,
                )
        axis.set_yticks(
            [y_base[direction] for direction, _ in DIRECTIONS],
            [label for _, label in DIRECTIONS],
        )
        axis.set_ylim(-0.55, 1.55)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_title(model_label, loc="left", fontweight="bold", pad=2.5)
        axis.text(
            0.995,
            0.94,
            f"{100 * retained_norm:.1f}% norm retained",
            transform=axis.transAxes,
            ha="right",
            va="top",
            color="#59636e",
            fontsize=7.0,
        )

    axes[0].set_xlim(-0.55, 4.55)
    axes[0].set_xticks((0, 1, 2, 3, 4))
    axes[1].set_xlim(-0.20, 2.95)
    axes[1].set_xticks((0, 0.5, 1.0, 1.5, 2.0, 2.5))
    axes[1].set_xlabel("Correct-margin damage", labelpad=3)
    fig.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker=style["marker"],
                color=style["color"],
                markerfacecolor=style["color"],
                markeredgecolor="white",
                markeredgewidth=0.45,
                linestyle="none",
                markersize=5.3,
                label=style["label"],
            )
            for style in ORDER_STYLE.values()
        ],
        loc="upper center",
        bbox_to_anchor=(0.70, 0.985),
        frameon=False,
        ncol=2,
        handletextpad=0.35,
        columnspacing=1.0,
        borderaxespad=0,
    )
    fig.subplots_adjust(left=0.39, right=0.985, top=0.83, bottom=0.17, hspace=0.52)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(output.with_suffix(".png"), dpi=240, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(args.data_root, args.output)


if __name__ == "__main__":
    main()
