#!/usr/bin/env python3
"""CPU-only, fixed-protocol rebuttal analysis of immutable E4 caches."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

SEED = 20261025
CONDITIONS = tuple(f'{c}_{o}' for o in ('original', 'swapped')
                   for c in ('structured_stress', 'preserve', 'lexical'))
GROUPS = ('strict_correct', 'one_side_correct', 'both_wrong')


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def cluster_id(row):
    if row['source'] == 'winoground':
        match = re.fullmatch(r'winoground_(\d+)_img[01]', row['original_sample_id'])
        if not match:
            raise ValueError(f"Unrecognized Winoground pair: {row['original_sample_id']}")
        return 'winoground_' + match[1]
    image = str(row['image_id'])
    if not image:
        raise ValueError('Missing image ID')
    return 'sugarcrepe_' + Path(image).stem


def is_test(cluster):
    # Fixed before outcomes are inspected; identical across models.
    key = f'{SEED}|{cluster}'.encode()
    return int(hashlib.sha256(key).hexdigest()[:16], 16) / 2**64 >= 0.70


def cosine(a, b):
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError('Nonfinite hidden state')
    norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    if (norms == 0).any():
        raise ValueError('Zero-norm hidden state')
    return 1 - np.einsum('ij,ij->i', a, b, dtype=np.float32) / norms


def extract(cache, layers, expected_n):
    """Keep compact indices, then use the original exporter's float32 geometry."""
    selected, items = {}, {}
    digest = hashlib.sha256()
    print(f'Scan {cache}', flush=True)
    with (cache / 'decision_state_metadata.jsonl').open('rb') as f:
        for number, line in enumerate(f, 1):
            digest.update(line)
            row = json.loads(line)
            layer = int(row['layer_id'])
            cond = row['condition_name']
            if layer not in layers or cond not in CONDITIONS:
                continue
            sid = row['subset_id']
            if sid not in items:
                items[sid] = {k: row[k] for k in (
                    'subset_id', 'model_alias', 'source', 'stress_type',
                    'behavior_group', 'original_sample_id', 'image_id', 'config_hash')}
                items[sid]['cluster_id'] = cluster_id(row)
            item = items[sid]
            for k in ('behavior_group', 'image_id', 'config_hash', 'model_alias'):
                if row[k] != item[k]:
                    raise ValueError(f'Inconsistent {k}: {sid}')
            if cond.startswith('structured_stress_'):
                order = cond.removeprefix('structured_stress_')
                margin = float(row['A_minus_B_margin'])
                key = f'margin_{order}'
                if key in item and item[key] != margin:
                    raise ValueError('Layer-dependent output logit')
                item[key] = margin
            key = (sid, layer)
            indices = selected.setdefault(key, {})
            if cond in indices:
                raise ValueError(f'Duplicate selected vector: {key}/{cond}')
            indices[cond] = int(row['vector_index'])
            if number % 500000 == 0:
                print(f'  scanned {number} metadata rows', flush=True)
    if len(items) != expected_n or len(selected) != expected_n * len(layers):
        raise ValueError(f'Incomplete item/layer coverage: {len(items)}, {len(selected)}')
    for key, indices in selected.items():
        if set(indices) != set(CONDITIONS):
            raise ValueError(f'Missing conditions: {key}')
    vectors = np.load(cache / 'decision_state_vectors.npy', mmap_mode='r')
    keys = sorted(selected)
    totals = {sid: np.zeros(7, dtype=np.float64) for sid in items}
    for start in range(0, len(keys), 128):
        batch = keys[start:start + 128]
        def states(cond):
            ix = [selected[k][cond] for k in batch]
            if min(ix) < 0 or max(ix) >= len(vectors):
                raise ValueError('Vector index outside array')
            return vectors[ix]
        distances = []
        for order in ('original', 'swapped'):
            anchor = states('preserve_' + order)
            distances.extend([cosine(states(c + '_' + order), anchor)
                              for c in ('structured_stress', 'lexical')])
        original = distances[0] - distances[1]
        swapped = distances[2] - distances[3]
        distances.extend([original, swapped, np.float32(.5) * (original + swapped)])
        for key, values in zip(batch, np.asarray(distances).T):
            totals[key[0]] += values
    labels_path = cache / 'behavior_group_labels.csv'
    labels = {}
    for row in csv.DictReader(labels_path.open()):
        if row['subset_id'] in labels:
            raise ValueError('Duplicate behavior label')
        labels[row['subset_id']] = row
    rows = []
    for sid in sorted(items):
        item = items[sid]
        label = labels[sid]
        if label['behavior_group'] != item['behavior_group'] or item['behavior_group'] not in GROUPS:
            raise ValueError('Unexpected/inconsistent behavioral group')
        so, lo, ss, ls = totals[sid][:4] / len(layers)
        item.update(stress_original=float(so), lexical_original=float(lo),
                    stress_swapped=float(ss), lexical_swapped=float(ls))
        for order in ('original', 'swapped'):
            value = label[order + '_correct']
            if value not in ('True', 'False'):
                raise ValueError('Missing/ambiguous correctness label')
            item['e1_correct_' + order] = int(value == 'True')
        item['e1_any_error'] = int(item['behavior_group'] != 'strict_correct')
        if item['e1_any_error'] != int(not (item['e1_correct_original'] and item['e1_correct_swapped'])):
            raise ValueError('E1 group disagrees with correctness')
        item['e4_any_error'] = int(not (item['margin_original'] > 0 and item['margin_swapped'] < 0))
        item['e4_tie'] = int(item['margin_original'] == 0 or item['margin_swapped'] == 0)
        item['confidence_min_abs_margin'] = min(abs(item['margin_original']), abs(item['margin_swapped']))
        item['confidence_mean_abs_margin'] = (abs(item['margin_original']) + abs(item['margin_swapped'])) / 2
        item['split'] = 'test' if is_test(item['cluster_id']) else 'train'
        rows.append(item)
    return rows, selected, vectors, {
        'metadata_sha256': digest.hexdigest(),
        'labels_sha256': hashlib.sha256(labels_path.read_bytes()).hexdigest(),
        'vector_shape': list(vectors.shape), 'vector_dtype': str(vectors.dtype),
        'vector_bytes': (cache / 'decision_state_vectors.npy').stat().st_size,
        'metadata_rows': number, 'selected_groups': len(selected),
        'full_vector_file_hashed': False,
    }, totals


def bootstrap_means(rows, fields, iterations):
    values = np.array([[r[k] for k in fields] for r in rows], dtype=float)
    clusters = sorted({r['cluster_id'] for r in rows})
    index = {c: i for i, c in enumerate(clusters)}
    sums = np.zeros((len(clusters), len(fields)))
    counts = np.zeros(len(clusters))
    for row, value in zip(rows, values):
        i = index[row['cluster_id']]
        sums[i] += value
        counts[i] += 1
    rng = np.random.default_rng(SEED)
    samples = []
    for _ in range(iterations):
        ix = rng.integers(len(clusters), size=len(clusters))
        samples.append(sums[ix].sum(axis=0) / counts[ix].sum())
    ci = np.quantile(samples, [.025, .975], axis=0)
    return values.mean(axis=0), ci, len(clusters)


def summarize(rows, iterations):
    output = []
    subsets = [('all', rows)] + [(g, [r for r in rows if r['behavior_group'] == g]) for g in GROUPS]
    fields = ['delta_original', 'delta_swapped', 'delta_balanced', 'order_gap',
              'both_positive', 'balanced_positive']
    for group, subset in subsets:
        if not subset:
            continue
        means, ci, nclusters = bootstrap_means(subset, fields, iterations)
        row = dict(group=group, n_items=len(subset), n_clusters=nclusters)
        for i, field in enumerate(fields):
            row[field] = float(means[i])
            row[field + '_ci_low'] = float(ci[0, i])
            row[field + '_ci_high'] = float(ci[1, i])
        output.append(row)
    return output


def predict(rows, iterations):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    rows = sorted(rows, key=lambda r: r['subset_id'])
    train = np.array([r['split'] == 'train' for r in rows])
    test = ~train
    train_clusters = {r['cluster_id'] for r in rows if r['split'] == 'train'}
    test_clusters = {r['cluster_id'] for r in rows if r['split'] == 'test'}
    assert not train_clusters & test_clusters
    features = {
        'stress_only': ['delta_balanced'],
        'confidence_only': ['confidence_min_abs_margin', 'confidence_mean_abs_margin'],
        'combined': ['confidence_min_abs_margin', 'confidence_mean_abs_margin', 'delta_balanced'],
        'stress_by_order_secondary': ['delta_original', 'delta_swapped'],
        'combined_by_order_secondary': ['confidence_min_abs_margin', 'confidence_mean_abs_margin', 'delta_original', 'delta_swapped'],
    }
    summary, predictions, fits = [], [], []
    test_rows = [r for r in rows if r['split'] == 'test']
    clusters = sorted(test_clusters)
    cluster_members = [np.array([i for i, r in enumerate(test_rows) if r['cluster_id'] == c]) for c in clusters]
    for outcome in ('e1_any_error', 'e4_any_error'):
        # Ties count as E4 errors; their frequency is explicitly recorded.
        y = np.array([r[outcome] for r in rows])
        if len(np.unique(y[train])) < 2 or len(np.unique(y[test])) < 2:
            raise ValueError('Single-class split; do not silently change split')
        scores = {}
        for name, keys in features.items():
            x = np.array([[r[k] for k in keys] for r in rows], dtype=float)
            model = make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=2000, random_state=SEED))
            model.fit(x[train], y[train])
            scores[name] = model.predict_proba(x[test])[:, 1]
            lr = model.named_steps['logisticregression']
            if int(lr.n_iter_[0]) >= 2000:
                raise ValueError('Logistic regression did not converge')
            fits.append(dict(outcome=outcome, model=name, features=keys,
                             standardized_coefficients=lr.coef_[0].tolist(),
                             intercept=float(lr.intercept_[0]),
                             train_mean=model.named_steps['standardscaler'].mean_.tolist(),
                             train_scale=model.named_steps['standardscaler'].scale_.tolist()))
        bootstrap = {name: [] for name in scores}
        differences = []
        secondary_differences = []
        rng = np.random.default_rng(SEED)
        for _ in range(iterations):
            ix = np.concatenate([cluster_members[i] for i in rng.integers(len(clusters), size=len(clusters))])
            yy = y[test][ix]
            if len(np.unique(yy)) < 2:
                continue
            metrics = {}
            for name, score in scores.items():
                metrics[name] = np.array([roc_auc_score(yy, score[ix]), average_precision_score(yy, score[ix])])
                bootstrap[name].append(metrics[name])
            differences.append(metrics['combined'] - metrics['confidence_only'])
            secondary_differences.append(metrics['combined_by_order_secondary'] - metrics['confidence_only'])
        for name, score in scores.items():
            ci = np.quantile(bootstrap[name], [.025, .975], axis=0)
            row = dict(outcome=outcome, model=name, n_train=int(train.sum()),
                       n_test=int(test.sum()), n_train_clusters=len(train_clusters),
                       n_test_clusters=len(test_clusters), train_errors=int(y[train].sum()),
                       test_errors=int(y[test].sum()), prevalence=float(y[test].mean()),
                       auc=float(roc_auc_score(y[test], score)), ap=float(average_precision_score(y[test], score)),
                       auc_ci_low=float(ci[0, 0]), auc_ci_high=float(ci[1, 0]),
                       ap_ci_low=float(ci[0, 1]), ap_ci_high=float(ci[1, 1]),
                       valid_bootstrap=len(bootstrap[name]))
            summary.append(row)
            for r, yy, pp in zip(test_rows, y[test], score):
                predictions.append(dict(subset_id=r['subset_id'], cluster_id=r['cluster_id'],
                                        outcome=outcome, model=name, label=int(yy), probability=float(pp)))
        for name, diffs, combined_name in [('combined_minus_confidence', differences, 'combined'),
                                          ('combined_by_order_minus_confidence_secondary', secondary_differences, 'combined_by_order_secondary')]:
            a = next(r for r in summary if r['outcome'] == outcome and r['model'] == combined_name)
            b = next(r for r in summary if r['outcome'] == outcome and r['model'] == 'confidence_only')
            ci = np.quantile(diffs, [.025, .975], axis=0)
            row = dict(a)
            row.update(model=name, auc=a['auc'] - b['auc'], ap=a['ap'] - b['ap'],
                       auc_ci_low=float(ci[0, 0]), auc_ci_high=float(ci[1, 0]),
                       ap_ci_low=float(ci[0, 1]), ap_ci_high=float(ci[1, 1]))
            summary.append(row)
    return summary, predictions, fits


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--layers', required=True)
    p.add_argument('--expected-n', type=int, required=True)
    p.add_argument('--predict', action='store_true')
    p.add_argument('--bootstrap', type=int, default=5000)
    p.add_argument('--prediction-bootstrap', type=int, default=2000)
    args = p.parse_args()
    start = time.time()
    args.output.mkdir(parents=True, exist_ok=False)
    lo, hi = map(int, args.layers.split('-'))
    layers = set(range(lo, hi + 1))
    rows, selected, vectors, audit, totals = extract(args.cache, layers, args.expected_n)
    # Means of distances and mean paired differences agree to sub-float32
    # precision; exact float32 paired differences are accumulated in extract.
    for row in rows:
        sid = row['subset_id']
        row['delta_original'] = float(totals[sid][4] / len(layers))
        row['delta_swapped'] = float(totals[sid][5] / len(layers))
        row['delta_balanced'] = float(totals[sid][6] / len(layers))
        row['order_gap'] = row['delta_swapped'] - row['delta_original']
        row['both_positive'] = int(row['delta_original'] > 0 and row['delta_swapped'] > 0)
        row['balanced_positive'] = int(row['delta_balanced'] > 0)
    del selected, vectors
    write_csv(args.output / 'item_scores.csv', rows)
    summary = summarize(rows, args.bootstrap)
    write_csv(args.output / 'group_summary.csv', summary)
    if args.predict:
        print('Fit train-only models and bootstrap held-out clusters', flush=True)
        prediction, predictions, fits = predict(rows, args.prediction_bootstrap)
        write_csv(args.output / 'prediction_summary.csv', prediction)
        write_csv(args.output / 'heldout_predictions.csv', predictions)
        dump(args.output / 'prediction_fits.json', fits)
    audit.update(status='COMPLETE', cache=str(args.cache.resolve()), layers=sorted(layers),
                 elapsed_seconds=time.time() - start, seed=SEED,
                 script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 metric='mean_layer[0.5 * sum_order(cosdist(stress,preserve)-cosdist(lexical,preserve))]',
                 group_counts=dict(Counter(r['behavior_group'] for r in rows)),
                 e1_e4_disagreement=sum(r['e1_any_error'] != r['e4_any_error'] for r in rows),
                 e4_ties=sum(r['e4_tie'] for r in rows),
                 bootstrap_iterations=args.bootstrap, prediction_bootstrap_iterations=args.prediction_bootstrap,
                 cluster='Winoground original paired example; SugarCrepe image ID',
                 prediction_split='SHA256(seed|cluster), 70% train / 30% test; no split search',
                 confidence='min and mean absolute A-minus-B logits across two orders; no signed correct margin',
                 uncertainty='Cluster bootstrap of items/test predictions, conditional on fixed fitted predictor and split; not training uncertainty',
                 scope='Offline retrospective diagnostic using constructed caption controls, not deployment-ready detection',
                 python=sys.version, numpy=np.__version__)
    dump(args.output / 'audit.json', audit)
    print(json.dumps({'output': str(args.output), 'groups': audit['group_counts'], 'seconds': audit['elapsed_seconds']}), flush=True)


if __name__ == '__main__':
    main()
