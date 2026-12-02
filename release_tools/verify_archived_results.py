"""Recompute published and follow-up statistics from the released scalar results."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


RESULTS = Path(__file__).resolve().parents[1] / "expected_results"
FOLLOWUP = RESULTS / "followup"
ORDERS = ("original", "swapped", "balanced")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_checkpoints():
    populations = {"sugarcrepe": 1000, "winoground": 800}
    cohorts = {}
    for directory in sorted((FOLLOWUP / "checkpoints").iterdir()):
        rows = read_csv(directory / "item_scores.csv")
        reported = read_json(directory / "summary.json")
        assert len(rows) == sum(populations.values())
        for dataset, total in populations.items():
            sample = sorted((r for r in rows if r["source"] == dataset), key=lambda r: r["subset_id"])
            ids = {r["subset_id"] for r in sample}
            assert len(ids) == len(sample) == total
            assert cohorts.setdefault(dataset, ids) == ids
            for group, ref in reported[dataset]["groups"].items():
                selected = [r for r in sample if group == "all" or r["strict_correct"] == "True"]
                clusters = {}
                for row in selected:
                    effects = np.array([float(row["effect_" + order]) for order in ORDERS])
                    np.testing.assert_allclose(effects[2], effects[:2].mean(), atol=1e-12)
                    clusters.setdefault(row["cluster"], []).append(effects)
                sums = np.array([np.sum(v, axis=0) for v in clusters.values()])
                counts = np.array([len(v) for v in clusters.values()])
                assert (len(selected), len(counts)) == (ref["n"], ref["n_clusters"])
                np.testing.assert_allclose(sums.sum(axis=0) / counts.sum(), ref["mean"], atol=1e-12)
                rng = np.random.default_rng(42)
                draws = []
                for _ in range(5000):
                    ix = rng.integers(0, len(counts), len(counts))
                    draws.append(sums[ix].sum(axis=0) / counts[ix].sum())
                np.testing.assert_allclose(np.quantile(draws, [0.025, 0.975], axis=0), ref["ci95"], atol=1e-12)
        print(f"{directory.name}: item counts, means and cluster intervals match")


def check_behavior():
    correlations = read_csv(FOLLOWUP / "behavior/E8_margin_correlations.csv")
    for directory in sorted((FOLLOWUP / "runtime_slot").iterdir()):
        rows = read_csv(FOLLOWUP / "behavior" / directory.name / "item_scores.csv")
        assert len({r["subset_id"] for r in rows}) == len(rows) == 7511
        gaps = {r["subset_id"]: float(r["order_gap"]) for r in rows}
        ref = next(r for r in correlations if (r["model"], r["stress_type"], r["cohort"], r["order"]) ==
                   (directory.name, "all", "e1_strict", "balanced"))
        strict = [r for r in rows if r["behavior_group"] == "strict_correct"]
        margins = [(float(r["margin_original"]) - float(r["margin_swapped"])) / 2 for r in strict]
        np.testing.assert_allclose(spearmanr(margins, [float(r["delta_balanced"]) for r in strict]).statistic,
                                   float(ref["spearman"]), atol=1e-12)
        slots = read_csv(directory / "slot_trials.csv")
        for summary in read_json(directory / "slot_summary.json"):
            if summary["cohort"] != "all":
                continue
            sample = [r for r in slots if r["caption"] == summary["caption"]]
            assert len({r["subset_id"] for r in sample}) == len(sample) == summary["n_items"]
            probabilities = [float(r["pA_conditional"]) for r in sample]
            gap = [float(r["fresh_order_gap"]) if r["fresh_order_gap"] else gaps[r["subset_id"]] for r in sample]
            np.testing.assert_allclose(spearmanr(probabilities, gap).statistic, summary["association"]["spearman"])
            np.testing.assert_allclose(np.mean(probabilities), summary["mean_pA"])
            np.testing.assert_allclose(np.mean([r["first_token_is_AB"] == "False" for r in sample]),
                                       summary["non_AB_first_token_rate"])
        if directory.name != "qwen3vl_4b":
            trials = read_json(directory / "runtime_trials.json")
            for mode, summary in read_json(directory / "runtime_summary.json").items():
                if not isinstance(summary, dict):
                    continue
                observed = [r for r in trials if r["mode"] == mode]
                assert len({(r["subset_id"], r["repeat"]) for r in observed}) == len(observed) == 72
                np.testing.assert_allclose(np.mean([r["seconds"] for r in observed]), summary["mean_seconds"])
        print(f"{directory.name}: margin and slot associations match")


def check_splits_and_paper():
    for seed in (43, 44, 45):
        rows = read_json(FOLLOWUP / "splits" / f"seed{seed}" / "random16_summary.json")
        assert len({(r["order"], r["alpha"], r["random_family"]) for r in rows}) == len(rows) == 24
        for row in rows:
            assert len(row["per_axis_mean"]) == 16 and row["seed"] == seed
            np.testing.assert_allclose(np.mean(row["per_axis_mean"]), row["mean"], atol=1e-12)
    for metric in read_csv(RESULTS / "paper_metrics.csv"):
        name = metric["model"] + "_" + metric["dataset"]
        rows = read_csv(RESULTS / "paper/structural" / name / "preserve_anchor_layer_mean_summary.csv")
        row = next(r for r in rows if r["scope"] == "layer_mean_overall")
        assert int(row["n_items"]) == int(metric["strict_n"])
        np.testing.assert_allclose(float(row["mean_preserve_anchor_delta_paired"]),
                                   float(metric["balanced_fixed_band_mean"]), atol=5e-6, rtol=0)
    print("Five paper cells and all three 16-direction splits match")


if __name__ == "__main__":
    check_checkpoints()
    check_behavior()
    check_splits_and_paper()
