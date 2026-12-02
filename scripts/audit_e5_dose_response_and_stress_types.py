#!/usr/bin/env python3
"""Audit held-out E5 dose response and stress-type functional specificity.

The script is analysis-only: it consumes an existing ``intervention_raw.jsonl``
and never loads a model. Repeated option orders and repeated random directions
are averaged within source item before bootstrap inference.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np


DIRECTIONS = ("stress_pc1", "preserve_pc1", "lexical_pc1", "random")
CONTROLS = ("random", "preserve_pc1", "lexical_pc1")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def bootstrap_mean(
    values: np.ndarray, *, iterations: int, seed: int
) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    estimates = np.empty(iterations, dtype=np.float64)
    for index in range(iterations):
        draw = rng.integers(0, len(values), size=len(values))
        estimates[index] = float(np.mean(values[draw]))
    return (
        float(np.mean(values)),
        float(np.quantile(estimates, 0.025)),
        float(np.quantile(estimates, 0.975)),
    )


def item_values(
    rows: Iterable[dict[str, Any]],
    *,
    alpha: float,
    stress_type: str | None = None,
) -> dict[str, dict[str, float]]:
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        if float(row.get("alpha", -1)) != float(alpha):
            continue
        if stress_type is not None and str(row.get("stress_type")) != stress_type:
            continue
        direction = str(row.get("direction_type"))
        if direction not in DIRECTIONS or row.get("delta_expected_margin") is None:
            continue
        grouped[(direction, str(row["subset_id"]))].append(
            float(row["delta_expected_margin"])
        )
    output: dict[str, dict[str, float]] = defaultdict(dict)
    for (direction, subset_id), values in grouped.items():
        output[direction][subset_id] = float(np.mean(values))
    return dict(output)


def infer_scope(
    values: dict[str, dict[str, float]],
    *,
    alpha: float,
    scope: str,
    group: str,
    iterations: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    effects = []
    for offset, direction in enumerate(DIRECTIONS):
        item_map = values.get(direction, {})
        deltas = np.asarray(list(item_map.values()), dtype=np.float64)
        damage = -deltas
        estimate, ci_low, ci_high = bootstrap_mean(
            damage, iterations=iterations, seed=seed + offset
        )
        effects.append(
            {
                "scope": scope,
                "group": group,
                "alpha": alpha,
                "direction_type": direction,
                "n_source_items": len(damage),
                "mean_margin_damage": estimate,
                "ci_low_95_margin_damage": ci_low,
                "ci_high_95_margin_damage": ci_high,
            }
        )

    stress = values.get("stress_pc1", {})
    contrasts = []
    ci_pass = True
    for offset, control in enumerate(CONTROLS, start=20):
        control_values = values.get(control, {})
        common = sorted(set(stress) & set(control_values))
        excess = np.asarray(
            [(-stress[item]) - (-control_values[item]) for item in common],
            dtype=np.float64,
        )
        estimate, ci_low, ci_high = bootstrap_mean(
            excess, iterations=iterations, seed=seed + offset
        )
        ci_pass = ci_pass and bool(len(excess)) and ci_low > 0
        contrasts.append(
            {
                "scope": scope,
                "group": group,
                "alpha": alpha,
                "control_direction": control,
                "n_source_items": len(common),
                "stress_minus_control_margin_damage": estimate,
                "ci_low_95": ci_low,
                "ci_high_95": ci_high,
                "pct_items_stress_more_damaging": (
                    float(np.mean(excess > 0)) if len(excess) else None
                ),
            }
        )
    stress_effect = next(
        row for row in effects if row["direction_type"] == "stress_pc1"
    )
    status = (
        "NOOP"
        if float(alpha) == 0.0
        else (
            "PASS"
            if ci_pass and stress_effect["ci_low_95_margin_damage"] > 0
            else "FAIL"
        )
    )
    return effects, contrasts, status


def audit(
    rows: list[dict[str, Any]], *, iterations: int, seed: int
) -> dict[str, Any]:
    alphas = sorted({float(row["alpha"]) for row in rows if row.get("alpha") is not None})
    stress_types = sorted(
        {
            str(row["stress_type"])
            for row in rows
            if row.get("stress_type") not in {None, "", "None"}
        }
    )
    dose_effects: list[dict[str, Any]] = []
    dose_contrasts: list[dict[str, Any]] = []
    dose_decisions: dict[str, str] = {}
    for alpha_index, alpha in enumerate(alphas):
        effects, contrasts, status = infer_scope(
            item_values(rows, alpha=alpha),
            alpha=alpha,
            scope="overall",
            group="overall",
            iterations=iterations,
            seed=seed + alpha_index * 100,
        )
        dose_effects.extend(effects)
        dose_contrasts.extend(contrasts)
        dose_decisions[str(alpha)] = status

    stress_type_effects: list[dict[str, Any]] = []
    stress_type_contrasts: list[dict[str, Any]] = []
    stress_type_decisions: dict[str, dict[str, str]] = {}
    for type_index, stress_type in enumerate(stress_types):
        stress_type_decisions[stress_type] = {}
        for alpha_index, alpha in enumerate(alphas):
            effects, contrasts, status = infer_scope(
                item_values(rows, alpha=alpha, stress_type=stress_type),
                alpha=alpha,
                scope="stress_type",
                group=stress_type,
                iterations=iterations,
                seed=seed + 10_000 + type_index * 1000 + alpha_index * 100,
            )
            stress_type_effects.extend(effects)
            stress_type_contrasts.extend(contrasts)
            stress_type_decisions[stress_type][str(alpha)] = status

    positive_alphas = [alpha for alpha in alphas if alpha > 0]
    stress_damage_by_alpha = {
        float(row["alpha"]): float(row["mean_margin_damage"])
        for row in dose_effects
        if row["direction_type"] == "stress_pc1"
    }
    monotonic = all(
        stress_damage_by_alpha[right] >= stress_damage_by_alpha[left]
        for left, right in zip(positive_alphas, positive_alphas[1:])
    )
    noop_rows = [row for row in rows if float(row.get("alpha", -1)) == 0.0]
    noop_margin_max = max(
        (abs(float(row.get("delta_expected_margin") or 0.0)) for row in noop_rows),
        default=0.0,
    )
    noop_flip_rate = (
        float(np.mean([bool(row.get("changed_choice")) for row in noop_rows]))
        if noop_rows
        else 0.0
    )
    return {
        "alphas": alphas,
        "stress_types": stress_types,
        "dose_effects": dose_effects,
        "dose_contrasts": dose_contrasts,
        "dose_decisions": dose_decisions,
        "stress_type_effects": stress_type_effects,
        "stress_type_contrasts": stress_type_contrasts,
        "stress_type_decisions": stress_type_decisions,
        "stress_damage_monotonic_over_positive_alphas": monotonic,
        "noop_margin_change_abs_max": noop_margin_max,
        "noop_choice_flip_rate": noop_flip_rate,
    }


def write_report(path: Path, result: dict[str, Any], input_path: Path) -> None:
    lines = [
        "# Held-out E5 Dose-Response and Stress-Type Audit",
        "",
        f"- input: `{input_path}`",
        f"- alpha values: `{result['alphas']}`",
        f"- stress types: `{result['stress_types']}`",
        f"- stress damage monotonic over positive alpha values: "
        f"`{result['stress_damage_monotonic_over_positive_alphas']}`",
        f"- no-op margin change absolute maximum: "
        f"`{result['noop_margin_change_abs_max']}`",
        f"- no-op choice flip rate: `{result['noop_choice_flip_rate']}`",
        "",
        "## Overall dose response",
        "",
        "| alpha | stress damage [95% CI] | vs random [95% CI] | "
        "vs preserve [95% CI] | vs lexical [95% CI] | decision |",
        "| ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for alpha in result["alphas"]:
        stress = next(
            row
            for row in result["dose_effects"]
            if row["alpha"] == alpha and row["direction_type"] == "stress_pc1"
        )
        controls = {
            row["control_direction"]: row
            for row in result["dose_contrasts"]
            if row["alpha"] == alpha
        }

        def interval(row: dict[str, Any], estimate_key: str, low: str, high: str) -> str:
            return (
                f"{row[estimate_key]:.5f} "
                f"[{row[low]:.5f}, {row[high]:.5f}]"
            )

        lines.append(
            "| "
            + " | ".join(
                [
                    str(alpha),
                    interval(
                        stress,
                        "mean_margin_damage",
                        "ci_low_95_margin_damage",
                        "ci_high_95_margin_damage",
                    ),
                    interval(
                        controls["random"],
                        "stress_minus_control_margin_damage",
                        "ci_low_95",
                        "ci_high_95",
                    ),
                    interval(
                        controls["preserve_pc1"],
                        "stress_minus_control_margin_damage",
                        "ci_low_95",
                        "ci_high_95",
                    ),
                    interval(
                        controls["lexical_pc1"],
                        "stress_minus_control_margin_damage",
                        "ci_low_95",
                        "ci_high_95",
                    ),
                    result["dose_decisions"][str(alpha)],
                ]
            )
            + " |"
        )
    max_alpha = max(result["alphas"])
    lines.extend(["", f"## Stress-type specificity at alpha={max_alpha}", ""])
    for stress_type in result["stress_types"]:
        effect = next(
            row
            for row in result["stress_type_effects"]
            if row["group"] == stress_type
            and row["alpha"] == max_alpha
            and row["direction_type"] == "stress_pc1"
        )
        lines.append(
            f"- {stress_type}: damage={effect['mean_margin_damage']:.5f}, "
            f"95% CI=[{effect['ci_low_95_margin_damage']:.5f}, "
            f"{effect['ci_high_95_margin_damage']:.5f}], "
            f"decision={result['stress_type_decisions'][stress_type][str(max_alpha)]}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-iterations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_jsonl(args.input)
    if not rows:
        raise ValueError(f"No rows found in {args.input}")
    result = audit(
        rows,
        iterations=int(args.bootstrap_iterations),
        seed=int(args.seed),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "alpha_direction_effects.csv", result["dose_effects"])
    write_csv(args.output_dir / "alpha_signed_contrasts.csv", result["dose_contrasts"])
    write_csv(
        args.output_dir / "stress_type_direction_effects.csv",
        result["stress_type_effects"],
    )
    write_csv(
        args.output_dir / "stress_type_signed_contrasts.csv",
        result["stress_type_contrasts"],
    )
    decision = {
        key: value
        for key, value in result.items()
        if key
        not in {
            "dose_effects",
            "dose_contrasts",
            "stress_type_effects",
            "stress_type_contrasts",
        }
    }
    (args.output_dir / "dose_response_and_stress_type_audit.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_report(
        args.output_dir / "dose_response_and_stress_type_report.md",
        result,
        args.input,
    )
    print("Held-out E5 dose-response and stress-type audit complete.")
    print(f"- input rows: {len(rows)}")
    print(f"- alpha values: {result['alphas']}")
    print(
        "- monotonic stress damage: "
        f"{result['stress_damage_monotonic_over_positive_alphas']}"
    )
    print(f"- output directory: {args.output_dir}")


if __name__ == "__main__":
    main()
