#!/usr/bin/env python3
"""Validate new axes and combine with the original three; do not pool splits."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('seed',type=int);p.add_argument('--smoke',action='store_true');a=p.parse_args()
ROOT=Path(__file__).resolve().parents[2]
old=ROOT/'outputs/followup/splits'/f'seed{a.seed}'
out=ROOT/'outputs/followup/random16'/f'seed{a.seed}'/('smoke' if a.smoke else 'full')
protocol=json.loads((out/'protocol.json').read_text());split=json.loads((old/'split_manifest.json').read_text())
assert protocol['evaluation_ids']==split['evaluation_ids'] and protocol['layer']==split['target_layer']
assert protocol['random_directions']==16 and protocol['seed']==a.seed
for f,h in protocol['inputs'].items():assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
assert (out/'COMPLETE.json').is_file()
ids=split['evaluation_ids'][:2] if a.smoke else split['evaluation_ids'];seen={};records={};imgs={};maxerr=0
names=[f'random{i}_{f}' for i in [0]+list(range(3,16)) for f in ['raw','orth']]
for path in sorted((out/'prompts').glob('*.json')):
    r=json.loads(path.read_text());key=(r['subset_id'],r['order']);assert key not in seen;seen[key]=1;imgs[key[0]]=r['image_id']
    assert {(x['direction'],x['alpha']) for x in r['results']}=={(n,al) for n in names for al in [0,.25,.5,.75,1]}
    previous=json.loads((old/'full/prompts'/path.name).read_text());baseline={(x['direction'],x['alpha']):x for x in previous['results']}
    for x in r['results']:
        assert abs(x['margin_damage']-(x['baseline_margin']-x['intervened_margin']))<1e-10
        assert np.isfinite([x['margin_damage'],x['first_order_prediction'],x['actual_movement_norm']]).all()
        if x['direction'].startswith('random0_'):assert x['margin_damage']==baseline[(x['direction'],x['alpha'])]['margin_damage']
    if path.with_suffix('.npz').exists():
        z=np.load(path.with_suffix('.npz'));pred=z['actual_deltas'].astype(float)@z['gradient'].astype(float)
        maxerr=max(maxerr,max(abs(pred[i]-x['first_order_prediction']) for i,x in enumerate(r['results'])))
    merged=dict(baseline);merged.update({(x['direction'],x['alpha']):x for x in r['results']})
    records[key]=merged
assert set(seen)=={(sid,o) for sid in ids for o in ['original','swapped']} and maxerr<1e-8
z=np.load(out/'directions.npz');oldz=np.load(old/'full/directions.npz')
for k in oldz.files:assert np.array_equal(z[k],oldz[k])
for i in range(16):assert max(abs(float(z[f'random{i}_orth']@z['readout_'+o])) for o in ['original','swapped'])<1e-5
(out/'validation.json').write_text(json.dumps(dict(passed=True,prompts=len(seen),random_axes=16,max_dot_error=maxerr,legacy_axis_parity=True),indent=2))
if a.smoke:print('SMOKE PASS',a.seed);raise SystemExit
_,inv=np.unique([imgs[s] for s in ids],return_inverse=True);nc=inv.max()+1
summary=[]
for family in ['raw','orth']:
 for alpha in [.25,.5,.75,1]:
  arr=[]
  for order in ['original','swapped']:
   arr.append(np.array([[records[(sid,order)][('stress_orth',alpha)]['margin_damage']-records[(sid,order)][(f'random{i}_{family}',alpha)]['margin_damage'] for i in range(16)] for sid in ids]))
  for order,x in [('original',arr[0]),('swapped',arr[1]),('balanced',(arr[0]+arr[1])/2)]:
   rng=np.random.default_rng(20261026);conditional=[];joint=[]
   totals=np.zeros((nc,16));np.add.at(totals,inv,x);counts=np.bincount(inv)
   for _ in range(5000):
    w=rng.multinomial(nc,np.full(nc,1/nc));axis_means=w@totals/(w@counts)
    conditional.append(axis_means.mean());joint.append(axis_means[rng.integers(16,size=16)].mean())
   summary.append(dict(seed=a.seed,order=order,alpha=alpha,random_family=family,mean=float(x.mean()),per_axis_mean=x.mean(0).tolist(),
       image_conditional_ci=np.quantile(conditional,[.025,.975]).tolist(),image_and_direction_ci=np.quantile(joint,[.025,.975]).tolist(),
       note='Pointwise within-split inference; first3 raw axes shared across splits. No pooling across overlapping splits.'))
(out/'random16_summary.json').write_text(json.dumps(summary,indent=2));print('COMPLETE',a.seed,len(summary))
