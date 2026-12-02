"""Validate smoke/full E13 arithmetic, complete coverage and split provenance."""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('split',type=Path);p.add_argument('--smoke',action='store_true');a=p.parse_args()
root=a.split/('smoke' if a.smoke else 'full');protocol=json.loads((root/'protocol.json').read_text());done=json.loads((root/'COMPLETE.json').read_text())
split=json.loads((a.split/'split_manifest.json').read_text());expected_ids=split['evaluation_ids'][:2] if a.smoke else split['evaluation_ids']
assert protocol['seed']==split['seed'] and protocol['layer']==split['target_layer']
assert protocol['evaluation_ids']==split['evaluation_ids'] and set(expected_ids).isdisjoint(split['discovery_ids'])
assert done['prompts']==2*len(expected_ids) and done['rows_per_prompt']==65 and done['smoke']==a.smoke
names=['stress_raw','stress_orth','preserve_raw','lexical_raw']+[f'random{i}_raw' for i in range(3)]+['preserve_orth','lexical_orth']+[f'random{i}_orth' for i in range(3)]+['local_readout']
expected={(n,x) for n in names for x in [0,.25,.5,.75,1]};seen=set();maxerr=0.;movementerr=0.;normerr=0.
for f in sorted((root/'prompts').glob('*.json')):
    obj=json.loads(f.read_text());key=(obj['subset_id'],obj['order']);assert key not in seen;seen.add(key)
    assert len(obj['results'])==65 and {(r['direction'],r['alpha']) for r in obj['results']}==expected
    if a.smoke:assert len(obj['checks'])==3 and all(c['legacy_function_exact'] for c in obj['checks'])
    with np.load(f.with_suffix('.npz')) as z:
        g=z['gradient'].astype(np.float64);h=z['baseline_state'].astype(np.float64);d=z['actual_deltas'].astype(np.float64)
        assert d.shape==(65,len(h)) and g.shape==h.shape and np.isfinite(d).all() and np.isfinite(g).all()
        predictions=d@g
        for i,r in enumerate(obj['results']):
            assert all(math.isfinite(r[k]) for k in ['baseline_margin','intervened_margin','margin_damage','first_order_prediction','nonlinear_residual','norm_before','norm_after'])
            assert abs(r['margin_damage']-(r['baseline_margin']-r['intervened_margin']))<1e-10
            assert abs(r['nonlinear_residual']-(r['margin_damage']-r['first_order_prediction']))<1e-10
            maxerr=max(maxerr,abs(predictions[i]-r['first_order_prediction']))
            movementerr=max(movementerr,abs(np.linalg.norm(d[i])-r['actual_movement_norm']))
            normerr=max(normerr,abs(np.linalg.norm(h-d[i])-r['norm_after']))
            if r['alpha']==0:assert not np.count_nonzero(d[i]) and r['margin_damage']==r['first_order_prediction']==0
assert seen=={(sid,o) for sid in expected_ids for o in ['original','swapped']}
assert maxerr<1e-8 and movementerr<.002 and normerr<.002
with np.load(root/'directions.npz') as z:
    orth={n:max(abs(float(z[n]@z['readout_'+o])) for o in ['original','swapped']) for n in names if n.endswith('_orth')}
    assert max(orth.values())<1e-5
for path,digest in protocol['inputs'].items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,path
audit=json.loads((a.split/'axes/local_readout_axes_audit.json').read_text())
assert audit['seed']==split['seed'] and audit['target_layer']==split['target_layer'] and audit['discovery_items_for_gradient_axis']==512
with (a.split/'axes/local_readout_gradient_audit.csv').open() as f:
    import csv
    gradient_ids={r['subset_id'] for r in csv.DictReader(f)}
assert gradient_ids==set(split['layer_and_gradient_discovery_ids'])
report=dict(status='PASS',smoke=a.smoke,seed=split['seed'],layer=split['target_layer'],prompts=len(seen),rows=65*len(seen),max_gradient_dot_error=maxerr,max_movement_error=movementerr,max_norm_error=normerr,orthogonality=orth)
(root/'validation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
