"""Compare the exploratory 32B run with smaller Qwen models on the same images."""
import argparse
import csv
from pathlib import Path

from item_scores import bootstrap_means, write_csv


ROOT = Path(__file__).resolve().parents[2]


def load_scores(path):
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    indexed = {row["subset_id"]: row for row in rows}
    assert len(indexed) == len(rows)
    return indexed


def compare(score_dir):
    big = load_scores(score_dir / "sugarcrepe_qwen3vl_32b/item_scores.csv")
    for model in ("qwen3vl_4b", "qwen3vl_8b"):
        small = load_scores(score_dir / model / "item_scores.csv")
        common = sorted(big.keys() & small.keys())
        assert len(common) == len(big) == 512
        for scope in ("all_512", "both_models_strict_correct"):
            rows = []
            for sid in common:
                large, other = big[sid], small[sid]
                assert large["cluster_id"] == other["cluster_id"]
                if scope == "both_models_strict_correct" and any(
                    row["behavior_group"] != "strict_correct" for row in (large, other)
                ):
                    continue
                x, y = float(other["delta_balanced"]), float(large["delta_balanced"])
                rows.append(dict(cluster_id=large["cluster_id"], small=x, big=y, difference=y-x))
            means, ci, clusters = bootstrap_means(rows, ("small", "big", "difference"), 5000)
            yield dict(smaller=model, scope=scope, n_items=len(rows), n_clusters=clusters,
                       smaller_mean=means[0], qwen32_mean=means[1], difference=means[2],
                       ci_low=ci[0, 2], ci_high=ci[1, 2])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-dir", type=Path, default=ROOT / "expected_results/followup/behavior")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/followup/qwen32_matched_exploratory.csv")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output, list(compare(args.score_dir)))
