#!/usr/bin/env python
"""Export paired stress-minus-random excess instability from S3E E3/E4 vectors.

This script is intended to run on the experiment server where vector `.npy`
artifacts are still available. It writes compact CSVs that can be copied back
locally without transferring multi-GB hidden-state arrays.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np


STRESS_ORIGINAL = "structured_stress_original"
STRESS_SWAPPED = "structured_stress_swapped"
PRESERVE_ORIGINAL = "preserve_original"
PRESERVE_SWAPPED = "preserve_swapped"
RANDOM_ORIGINAL = "random_negative_original"
RANDOM_SWAPPED = "random_negative_swapped"
LEXICAL_ORIGINAL = "lexical_original"
LEXICAL_SWAPPED = "lexical_swapped"

REQUIRED_CONDITIONS = {
    STRESS_ORIGINAL,
    STRESS_SWAPPED,
    PRESERVE_ORIGINAL,
    PRESERVE_SWAPPED,
    RANDOM_ORIGINAL,
    RANDOM_SWAPPED,
}
OPTIONAL_CONDITIONS = {LEXICAL_ORIGINAL, LEXICAL_SWAPPED}

ROW_FIELDS = [
    "model_alias",
    "stage",
    "subset_id",
    "source",
    "stress_type",
    "behavior_group",
    "layer_id",
    "stress_original_score",
    "random_original_score",
    "excess_original",
    "stress_swapped_score",
    "random_swapped_score",
    "excess_swapped",
    "paired_excess_mean",
    "stress_order_distance",
    "random_order_distance",
    "order_excess",
    "lexical_original_score",
    "stress_minus_lexical_original",
    "lexical_swapped_score",
    "stress_minus_lexical_swapped",
    "stress_minus_lexical_mean",
]

SUMMARY_FIELDS = [
    "model_alias",
    "stage",
    "scope",
    "group",
    "layer_id",
    "n",
    "paired_excess_mean_mean",
    "paired_excess_mean_median",
    "paired_excess_mean_std",
    "paired_excess_mean_sem",
    "paired_excess_mean_ci_low",
    "paired_excess_mean_ci_high",
    "paired_excess_mean_pct_gt0",
    "excess_original_mean",
    "excess_swapped_mean",
    "order_excess_mean",
    "stress_minus_lexical_mean_mean",
]


@dataclass(frozen=True)
class ExportResult:
    model_alias: str
    model_dir: Path
    output_dir: Path
    n_rows: int
    skipped_reason: str | None = None


def parse_csv_list(value: str | None) -> set[str] | None:
    if not value:
        return None
    return {item.strip() for item in value.split(",") if item.strip()}


def parse_int_csv(value: str | None) -> set[int] | None:
    if not value:
        return None
    return {int(item.strip()) for item in value.split(",") if item.strip()}


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return float("nan")
    return float(1.0 - float(np.dot(a, b) / denom))


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def model_alias_from_dir(model_dir: Path) -> str:
    # E6: .../e6_cross_model_profiling/<alias>/e3_stress_specificity
    if model_dir.parent.parent.name == "e6_cross_model_profiling":
        return model_dir.parent.name
    # Standalone: .../e3_stress_specificity/<alias>
    return model_dir.name


def stage_from_dir(model_dir: Path) -> str:
    name = model_dir.name
    if name in {"e3_stress_specificity", "e4_layer_direction_structure"}:
        return name.split("_", 1)[0].upper()
    parent = model_dir.parent.name
    if parent in {"e3_stress_specificity", "e4_layer_direction_structure"}:
        return parent.split("_", 1)[0].upper()
    return "unknown"


def vector_path_for(model_dir: Path) -> Path:
    return model_dir / "decision_state_vectors.npy"


def metadata_path_for(model_dir: Path) -> Path:
    return model_dir / "decision_state_metadata.jsonl"


def discover_model_dirs(root: Path, *, stage: str = "e3", models: set[str] | None = None) -> list[Path]:
    stage_dir = "e3_stress_specificity" if stage.lower() == "e3" else "e4_layer_direction_structure"
    candidates: list[Path] = []

    standalone_parent = root / stage_dir
    if standalone_parent.exists():
        candidates.extend(path for path in standalone_parent.iterdir() if path.is_dir())

    e6_parent = root / "e6_cross_model_profiling"
    if e6_parent.exists():
        candidates.extend(path / stage_dir for path in e6_parent.iterdir() if path.is_dir() and path.name != "combined")

    ready = []
    for model_dir in candidates:
        alias = model_alias_from_dir(model_dir)
        if models is not None and alias not in models:
            continue
        if vector_path_for(model_dir).exists() and metadata_path_for(model_dir).exists():
            ready.append(model_dir)
    return sorted(set(ready), key=lambda path: (model_alias_from_dir(path), str(path)))


def _row_meta(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    for row in rows.values():
        return row
    return {}


def build_paired_rows(
    vectors: np.ndarray,
    metadata_rows: Iterable[dict[str, Any]],
    *,
    model_alias: str,
    stage: str,
    behavior_groups: set[str],
    layers: set[int] | None,
) -> list[dict[str, Any]]:
    by_sample_layer: dict[tuple[str, int], dict[str, dict[str, Any]]] = defaultdict(dict)
    wanted = REQUIRED_CONDITIONS | OPTIONAL_CONDITIONS
    for row in metadata_rows:
        condition = str(row.get("condition_name") or "")
        if condition not in wanted:
            continue
        behavior_group = str(row.get("behavior_group") or "")
        if behavior_group not in behavior_groups:
            continue
        layer_id = int(row.get("layer_id", row.get("layer", -1)))
        if layers is not None and layer_id not in layers:
            continue
        subset_id = str(row.get("subset_id") or "")
        if not subset_id:
            continue
        by_sample_layer[(subset_id, layer_id)][condition] = row

    output_rows: list[dict[str, Any]] = []
    for (subset_id, layer_id), rows in sorted(by_sample_layer.items()):
        if not REQUIRED_CONDITIONS.issubset(rows):
            continue

        def vec(condition: str) -> np.ndarray:
            return np.asarray(vectors[int(rows[condition]["vector_index"])], dtype=np.float32)

        stress_original_score = cosine_distance(vec(STRESS_ORIGINAL), vec(PRESERVE_ORIGINAL))
        random_original_score = cosine_distance(vec(RANDOM_ORIGINAL), vec(PRESERVE_ORIGINAL))
        stress_swapped_score = cosine_distance(vec(STRESS_SWAPPED), vec(PRESERVE_SWAPPED))
        random_swapped_score = cosine_distance(vec(RANDOM_SWAPPED), vec(PRESERVE_SWAPPED))
        excess_original = stress_original_score - random_original_score
        excess_swapped = stress_swapped_score - random_swapped_score
        stress_order_distance = cosine_distance(vec(STRESS_ORIGINAL), vec(STRESS_SWAPPED))
        random_order_distance = cosine_distance(vec(RANDOM_ORIGINAL), vec(RANDOM_SWAPPED))

        lexical_original_score = ""
        lexical_swapped_score = ""
        stress_minus_lexical_original = ""
        stress_minus_lexical_swapped = ""
        stress_minus_lexical_mean = ""
        if LEXICAL_ORIGINAL in rows:
            lexical_original_score = cosine_distance(vec(LEXICAL_ORIGINAL), vec(PRESERVE_ORIGINAL))
            stress_minus_lexical_original = stress_original_score - lexical_original_score
        if LEXICAL_SWAPPED in rows:
            lexical_swapped_score = cosine_distance(vec(LEXICAL_SWAPPED), vec(PRESERVE_SWAPPED))
            stress_minus_lexical_swapped = stress_swapped_score - lexical_swapped_score
        lexical_deltas = [
            value
            for value in (stress_minus_lexical_original, stress_minus_lexical_swapped)
            if isinstance(value, float) and np.isfinite(value)
        ]
        if lexical_deltas:
            stress_minus_lexical_mean = float(np.mean(lexical_deltas))

        meta = _row_meta(rows)
        output_rows.append(
            {
                "model_alias": model_alias,
                "stage": stage,
                "subset_id": subset_id,
                "source": meta.get("source", ""),
                "stress_type": meta.get("stress_type", ""),
                "behavior_group": meta.get("behavior_group", ""),
                "layer_id": layer_id,
                "stress_original_score": stress_original_score,
                "random_original_score": random_original_score,
                "excess_original": excess_original,
                "stress_swapped_score": stress_swapped_score,
                "random_swapped_score": random_swapped_score,
                "excess_swapped": excess_swapped,
                "paired_excess_mean": float(np.mean([excess_original, excess_swapped])),
                "stress_order_distance": stress_order_distance,
                "random_order_distance": random_order_distance,
                "order_excess": stress_order_distance - random_order_distance,
                "lexical_original_score": lexical_original_score,
                "stress_minus_lexical_original": stress_minus_lexical_original,
                "lexical_swapped_score": lexical_swapped_score,
                "stress_minus_lexical_swapped": stress_minus_lexical_swapped,
                "stress_minus_lexical_mean": stress_minus_lexical_mean,
            }
        )
    return output_rows


def _float_values(rows: list[dict[str, Any]], key: str) -> np.ndarray:
    values = []
    for row in rows:
        value = row.get(key, "")
        if value == "" or value is None:
            continue
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(parsed):
            values.append(parsed)
    return np.asarray(values, dtype=np.float64)


def bootstrap_ci(values: np.ndarray, *, iterations: int, seed: int) -> tuple[float, float]:
    if len(values) == 0:
        return float("nan"), float("nan")
    if len(values) == 1 or iterations <= 0:
        mean_value = float(np.mean(values))
        return mean_value, mean_value
    rng = np.random.default_rng(seed)
    means = np.empty(iterations, dtype=np.float64)
    for idx in range(iterations):
        sample = rng.choice(values, size=len(values), replace=True)
        means[idx] = np.mean(sample)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def summary_row(rows: list[dict[str, Any]], *, scope: str, group: str, layer_id: int | str, bootstrap_iterations: int, seed: int) -> dict[str, Any]:
    paired = _float_values(rows, "paired_excess_mean")
    ci_low, ci_high = bootstrap_ci(paired, iterations=bootstrap_iterations, seed=seed)
    stress_minus_lexical = _float_values(rows, "stress_minus_lexical_mean")
    return {
        "model_alias": rows[0].get("model_alias", "") if rows else "",
        "stage": rows[0].get("stage", "") if rows else "",
        "scope": scope,
        "group": group,
        "layer_id": layer_id,
        "n": len(paired),
        "paired_excess_mean_mean": float(np.mean(paired)) if len(paired) else "",
        "paired_excess_mean_median": float(np.median(paired)) if len(paired) else "",
        "paired_excess_mean_std": float(np.std(paired, ddof=1)) if len(paired) > 1 else 0.0 if len(paired) == 1 else "",
        "paired_excess_mean_sem": float(np.std(paired, ddof=1) / np.sqrt(len(paired))) if len(paired) > 1 else 0.0 if len(paired) == 1 else "",
        "paired_excess_mean_ci_low": ci_low if len(paired) else "",
        "paired_excess_mean_ci_high": ci_high if len(paired) else "",
        "paired_excess_mean_pct_gt0": float(np.mean(paired > 0)) if len(paired) else "",
        "excess_original_mean": float(np.mean(_float_values(rows, "excess_original"))) if rows else "",
        "excess_swapped_mean": float(np.mean(_float_values(rows, "excess_swapped"))) if rows else "",
        "order_excess_mean": float(np.mean(_float_values(rows, "order_excess"))) if rows else "",
        "stress_minus_lexical_mean_mean": float(np.mean(stress_minus_lexical)) if len(stress_minus_lexical) else "",
    }


def build_summary_rows(rows: list[dict[str, Any]], *, bootstrap_iterations: int, seed: int) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    layers = sorted({int(row["layer_id"]) for row in rows})
    for layer_id in layers:
        layer_rows = [row for row in rows if int(row["layer_id"]) == layer_id]
        summary.append(summary_row(layer_rows, scope="overall", group="overall", layer_id=layer_id, bootstrap_iterations=bootstrap_iterations, seed=seed))
        for field, scope in [("source", "source"), ("stress_type", "stress_type"), ("behavior_group", "behavior_group")]:
            groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for row in layer_rows:
                groups[str(row.get(field) or "unknown")].append(row)
            for group, group_rows in sorted(groups.items()):
                summary.append(summary_row(group_rows, scope=scope, group=group, layer_id=layer_id, bootstrap_iterations=bootstrap_iterations, seed=seed))
    return summary


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def export_model(
    model_dir: Path,
    output_root: Path,
    *,
    behavior_groups: set[str],
    layers: set[int] | None = None,
    bootstrap_iterations: int = 2000,
    seed: int = 42,
) -> ExportResult:
    model_alias = model_alias_from_dir(model_dir)
    stage = stage_from_dir(model_dir)
    vector_path = vector_path_for(model_dir)
    metadata_path = metadata_path_for(model_dir)
    output_dir = output_root / model_alias / stage.lower()
    if not vector_path.exists():
        return ExportResult(model_alias, model_dir, output_dir, 0, skipped_reason=f"missing {vector_path.name}")
    if not metadata_path.exists():
        return ExportResult(model_alias, model_dir, output_dir, 0, skipped_reason=f"missing {metadata_path.name}")

    vectors = np.load(vector_path, mmap_mode="r")
    rows = build_paired_rows(
        vectors,
        read_jsonl(metadata_path),
        model_alias=model_alias,
        stage=stage,
        behavior_groups=behavior_groups,
        layers=layers,
    )
    write_csv(output_dir / "paired_excess_instability.csv", rows, ROW_FIELDS)
    write_csv(
        output_dir / "paired_excess_summary.csv",
        build_summary_rows(rows, bootstrap_iterations=bootstrap_iterations, seed=seed),
        SUMMARY_FIELDS,
    )
    return ExportResult(model_alias, model_dir, output_dir, len(rows))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/s3e"), help="S3E output root containing e3/e4 output directories.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/s3e/paired_excess_instability"), help="Directory for compact CSV exports.")
    parser.add_argument("--stage", choices=["e3", "e4"], default="e3", help="Vector artifact stage to export from.")
    parser.add_argument("--models", default=None, help="Comma-separated model aliases. Default: all discovered models with vectors.")
    parser.add_argument("--layers", default=None, help="Comma-separated layer ids. Default: all layers present in the selected stage.")
    parser.add_argument("--behavior-groups", default="strict_correct", help="Comma-separated behavior groups to include.")
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    models = parse_csv_list(args.models)
    layers = parse_int_csv(args.layers)
    behavior_groups = parse_csv_list(args.behavior_groups) or {"strict_correct"}

    model_dirs = discover_model_dirs(args.root, stage=args.stage, models=models)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = [
        export_model(
            model_dir,
            args.output_dir,
            behavior_groups=behavior_groups,
            layers=layers,
            bootstrap_iterations=args.bootstrap_iterations,
            seed=args.seed,
        )
        for model_dir in model_dirs
    ]

    skipped = []
    if models is not None:
        found = {result.model_alias for result in results}
        skipped.extend({"model_alias": model, "reason": "not discovered with required vector artifacts"} for model in sorted(models - found))
    skipped.extend({"model_alias": result.model_alias, "reason": result.skipped_reason or ""} for result in results if result.skipped_reason)
    write_csv(args.output_dir / "skipped_models.csv", skipped, ["model_alias", "reason"])

    print("S3E paired excess instability export complete.")
    print(f"- root: {args.root}")
    print(f"- stage: {args.stage.upper()}")
    print(f"- output_dir: {args.output_dir}")
    print(f"- behavior_groups: {','.join(sorted(behavior_groups))}")
    if layers is not None:
        print(f"- layers: {','.join(str(layer) for layer in sorted(layers))}")
    print("Models:")
    for result in results:
        status = f"SKIPPED ({result.skipped_reason})" if result.skipped_reason else f"rows={result.n_rows}"
        print(f"- {result.model_alias}: {status}")
    if not results:
        print("- none discovered")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
