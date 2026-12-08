"""Summarize Gemma-3 margin damage on held-out items by baseline correctness."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.splits.summarize import bootstrap, write_csv


def summarize(run_dir, manifest):
    with manifest.open() as handle:
        images = {r["subset_id"]: r["image_id"] for r in map(json.loads, handle)}
    with (run_dir / "heldout_split_manifest.csv").open() as handle:
        split = list(csv.DictReader(handle))
    evaluation = {r["subset_id"] for r in split if r["split"] == "evaluation"}
    discovery = {r["subset_id"] for r in split if r["split"] == "discovery"}
    assert {images[i] for i in evaluation}.isdisjoint(images[i] for i in discovery)

    baseline = {}
    samples = defaultdict(list)
    seen = set()
    with (run_dir / "intervention_raw.jsonl").open() as handle:
        for row in map(json.loads, handle):
            sid = row["subset_id"]
            order = row["condition_name"].rsplit("_", 1)[1]
            alpha = float(row["alpha"])
            key = (sid, order, row["direction_id"], alpha)
            assert sid in evaluation and order in ("original", "swapped") and key not in seen
            seen.add(key)
            margin = float(row["baseline_expected_margin"])
            assert baseline.setdefault((sid, order), margin) == margin
            samples[sid, order, row["direction_type"], alpha].append(-float(row["delta_expected_margin"]))

    values = {k: float(np.mean(v)) for k, v in samples.items()}
    for sid, order, direction, alpha in list(values):
        if order == "original":
            values[sid, "balanced", direction, alpha] = (
                values[sid, order, direction, alpha] + values[sid, "swapped", direction, alpha]
            ) / 2
    fresh = {sid for sid in evaluation if all(baseline[sid, o] > 0 for o in ("original", "swapped"))}
    for name, cohort in (("all_prespecified", evaluation), ("fresh_strict_correct", fresh)):
        ids = sorted(cohort)
        clusters = [images[sid] for sid in ids]
        for order in ("original", "swapped", "balanced"):
            measures = [(alpha, "stress_damage", None) for alpha in (0, .25, .5, .75, 1)]
            for direction in ("preserve_pc1_energy_matched", "lexical_pc1_energy_matched", "random_energy_matched"):
                measures.append((1, "stress-minus-" + direction, direction))
            for alpha, label, control in measures:
                damage = [values[sid, order, "stress_pc1", alpha] for sid in ids]
                if control is not None:
                    damage = np.asarray(damage) - [values[sid, order, control, alpha] for sid in ids]
                yield dict(cohort=f"{name}_{len(ids)}", order=order, alpha=alpha, label=label,
                           **bootstrap(damage, clusters))


if __name__ == "__main__":
    base = ROOT / "outputs/followup/image_controls"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=base / "results/E12_gemma_intervention")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/s3e/aaai_public/frozen_by_dataset/sugarcrepe/s3e_aaai_sugarcrepe_seed42.jsonl")
    parser.add_argument("--output", type=Path, default=base / "E12_gemma_full_and_fresh_correct.csv")
    args = parser.parse_args()
    rows = list(summarize(args.run_dir, args.manifest))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output, rows)
