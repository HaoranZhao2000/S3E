"""Gate full run on observation invariants, independent dot products, old-output parity."""
import json, sys
from pathlib import Path
import numpy as np
from run import save
root,legacy=map(Path,sys.argv[1:3]); old={}
with open(legacy/'intervention_raw.jsonl') as f:
    for line in f:
        r=json.loads(line)
        if float(r['alpha'])==1 and r['direction_type'] in ['stress_orthogonal_local_readout','preserve_pc1_energy_matched']:
            old[(str(r['subset_id']),r['condition_name'],r['direction_type'])]=r
comparisons=[]; checked=0
for p in sorted((root/'prompts').glob('*.json')):
    obj=json.loads(p.read_text()); arr=np.load(p.with_suffix('.npz'))
    predicted=arr['actual_deltas'].astype(np.float64)@arr['gradient'].astype(np.float64)
    assert np.allclose(predicted,[r['first_order_prediction'] for r in obj['results']],rtol=1e-10,atol=1e-10)
    assert len(obj['checks'])==3 and all(c['legacy_function_exact'] for c in obj['checks'])
    for r in obj['results']:
        if r['alpha']!=1 or r['direction'] not in ['stress_orth','preserve_raw']:continue
        direction={'stress_orth':'stress_orthogonal_local_readout','preserve_raw':'preserve_pc1_energy_matched'}[r['direction']]
        prior=old[(str(obj['subset_id']),'structured_stress_'+obj['order'],direction)]
        comparisons.append(dict(subset_id=obj['subset_id'],order=obj['order'],direction=r['direction'],
            baseline_difference=r['baseline_margin']-prior['baseline_expected_margin'],
            intervened_difference=r['intervened_margin']-prior['intervened_expected_margin']))
    checked+=1
assert checked==4,checked
maxdiff=max(abs(r[k]) for r in comparisons for k in ['baseline_difference','intervened_difference'])
# Numeric reproduction gate fixed before results; supports minor BF16 backend drift.
report=dict(prompts=checked,independent_gradient_checks=True,comparisons=comparisons,max_absolute_historical_difference=maxdiff,tolerance=.25,passed=maxdiff<=.25)
save(root/'smoke_validation.json',report)
assert report['passed'],report
print('PASS smoke validation:',json.dumps(report),flush=True)
