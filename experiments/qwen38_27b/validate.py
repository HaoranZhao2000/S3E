#!/usr/bin/env python3
import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / 'outputs/followup/qwen38_27b'
P=PKG
sys.path.insert(0,str(ROOT/'scripts'))
from export_s3e_paired_excess_instability import cosine_distance
p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');a=p.parse_args()
plan=json.loads((P/'plan.json').read_text());errors=[];counts={};invalid={}
for ds,spec in plan['datasets'].items():
    files=sorted((P/('smoke' if a.smoke else 'results')/ds).glob('*.json'))
    expected=[json.loads(x)['subset_id'] for x in Path(spec['path']).read_text().splitlines()]
    if a.smoke:expected=expected[:2]
    assert {f.stem for f in files}==set(expected)
    invalid[ds]=0
    for f in files:
        r=json.loads(f.read_text());v=np.load(f.with_suffix('.npz'))
        assert len(v.files)==6 and all(v[k].shape==(32,5120) and np.isfinite(v[k]).all() for k in v.files)
        for o in ['original','swapped']:
            d=r['details']['structured_stress_'+o]
            invalid[ds]+=int(d['greedy_response'] not in ['A','B','A.','B.'])
            old=np.mean([cosine_distance(s,pr)-cosine_distance(l,pr) for s,pr,l in zip(v['structured_stress_'+o],v['preserve_'+o],v['lexical_'+o])])
            errors.append(abs(old-r['effect_'+o]))
    counts[ds]=len(files)
assert max(errors)<1e-6
if a.smoke:assert (P/'SMOKE_PASS.json').is_file()
result=dict(passed=True,counts=counts,invalid_stress_responses=invalid,legacy_metric_max_error=max(errors))
(P/('smoke_validation.json' if a.smoke else 'completion_audit.json')).write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
