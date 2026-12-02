#!/usr/bin/env python3
"""Recompute published image contrasts with image-cluster uncertainty and selection summaries."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import item_scores as a
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"release_tools"))
from audit_image_control_matched_behavior import load_behavior_from_metadata

p = argparse.ArgumentParser()
p.add_argument('--source-audit', type=Path, required=True)
p.add_argument('--aligned-items', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
args = p.parse_args()
audit = json.loads(args.source_audit.read_text())
aligned = {r['subset_id']: r for r in csv.DictReader(args.aligned_items.open())}
out, selections, item_rows = [], [], []
for condition in ('blank', 'shuffled'):
    behavior = load_behavior_from_metadata(Path(audit['behavior'][condition]['path']), condition)
    scores = {r['subset_id']: float(r['preserve_anchor_delta_paired_mean']) for r in csv.DictReader(open(audit['score_inputs'][condition]['path']))}
    available = set(behavior['complete_ids']) & set(aligned)
    assert len(available) == 1000
    base = {sid for sid in available if int(aligned[sid]['e4_any_error']) == 0}
    retained = base & behavior['strict_correct_ids']
    excluded = base - retained
    diffs = []
    for sid in sorted(retained):
        row = aligned[sid]
        delta = float(row['delta_balanced']) - scores[sid]
        diffs.append(dict(cluster_id=row['cluster_id'], difference=delta))
        item_rows.append(dict(subset_id=sid, cluster_id=row['cluster_id'], condition=condition, aligned=float(row['delta_balanced']), control=scores[sid], difference=delta))
    mean, ci, n = a.bootstrap_means(diffs, ['difference'], 5000)
    prior = next(r for r in audit['pairwise_strict_contrasts'] if r['contrast'] == 'aligned_minus_' + condition)
    assert len(retained) == prior['n_matched_items']
    assert abs(mean[0] - prior['mean_paired_difference']) < 1e-9
    out.append(dict(contrast='aligned_minus_' + condition, n_tested=len(available), n_aligned_correct=len(base),
                    n_retained=len(retained), n_clusters=n, retention=len(retained)/len(base),
                    difference=float(mean[0]), ci_low=float(ci[0,0]), ci_high=float(ci[1,0]),
                    published_mean_reproduced=True))
    fields = ['delta_balanced', 'confidence_min_abs_margin', 'confidence_mean_abs_margin']
    for field in fields:
        x = np.array([float(aligned[sid][field]) for sid in sorted(retained)])
        y = np.array([float(aligned[sid][field]) for sid in sorted(excluded)])
        pooled = np.sqrt((x.var(ddof=1) + y.var(ddof=1))/2)
        selections.append(dict(condition=condition, characteristic=field, n_retained=len(x), n_excluded=len(y),
                               retained_mean=float(x.mean()), excluded_mean=float(y.mean()),
                               standardized_difference=float((x.mean()-y.mean())/pooled)))
    for kind in sorted({aligned[sid]['stress_type'] for sid in base}):
        x = np.array([aligned[sid]['stress_type'] == kind for sid in sorted(retained)],dtype=float)
        y = np.array([aligned[sid]['stress_type'] == kind for sid in sorted(excluded)],dtype=float)
        pooled = np.sqrt((x.var(ddof=1) + y.var(ddof=1))/2)
        selections.append(dict(condition=condition, characteristic='fraction_'+kind, n_retained=len(x), n_excluded=len(y),
                               retained_mean=float(x.mean()), excluded_mean=float(y.mean()),
                               standardized_difference=float((x.mean()-y.mean())/pooled) if pooled else 0.))
args.output.mkdir(parents=True, exist_ok=False)
a.write_csv(args.output/'contrasts.csv', out)
a.write_csv(args.output/'selection.csv', selections)
a.write_csv(args.output/'paired_items.csv', item_rows)
a.dump(args.output/'audit.json', dict(status='COMPLETE', source_audit=str(args.source_audit),
                                     source_audit_sha256=hashlib.sha256(args.source_audit.read_bytes()).hexdigest(),
                                     aligned_items_sha256=hashlib.sha256(args.aligned_items.read_bytes()).hexdigest(),
                                     script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                     bootstrap_iterations=5000, seed=a.SEED,
                                     selection_base='Aligned E4 strict-correct items among the 1000 evaluated image-control items',
                                     limitation='Source-image cluster bootstrap conditional on the single existing shuffle; does not account for shared shuffled target images or new permutations'))
print(json.dumps(out), flush=True)
