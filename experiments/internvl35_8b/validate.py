#!/usr/bin/env python3
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / 'outputs/followup/internvl35_8b'
P=PKG
sys.path.insert(0,str(ROOT/'scripts'))
from export_s3e_paired_excess_instability import cosine_distance
p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');a=p.parse_args()
plan=json.loads((P/'plan.json').read_text());errors=[];counts={};invalid={}
for ds,spec in plan['datasets'].items():
    files=sorted((P/('smoke' if a.smoke else 'results')/ds).glob('*.json'))
    assert hashlib.sha256(Path(spec['path']).read_bytes()).hexdigest()==spec['sha256']
    inputs={r['subset_id']:r for r in map(json.loads,Path(spec['path']).read_text().splitlines())}
    expected=list(inputs)
    if a.smoke:expected=expected[:2]
    assert {f.stem for f in files}==set(expected)
    invalid[ds]=0
    for f in files:
        r=json.loads(f.read_text());v=np.load(f.with_suffix('.npz'))
        assert len(v.files)==6 and all(v[k].shape==(18,4096) and np.isfinite(v[k]).all() for k in v.files)
        fields={'positive':'positive_caption','stress':'stress_caption','preserve':'preserve_caption','lexical_control':'lexical_control_caption'}
        inp=inputs[r['subset_id']]
        for name,c in plan['conditions'].items():
            prompt=plan['template'].format(caption_A=inp[fields[c['caption_A']]],caption_B=inp[fields[c['caption_B']]])
            assert hashlib.sha256(prompt.encode()).hexdigest()==r['details'][name]['prompt_sha256']
        assert r['strict_correct']==all(r['details']['structured_stress_'+o]['correct'] for o in ['original','swapped'])
        assert abs(r['effect_balanced']-(r['effect_original']+r['effect_swapped'])/2)<1e-14
        for o in ['original','swapped']:
            d=r['details']['structured_stress_'+o]
            assert d['correct']==(d['greedy_response'] in (['A','A.'] if o=='original' else ['B','B.']))
            invalid[ds]+=int(d['greedy_response'] not in ['A','B','A.','B.'])
            old=np.mean([cosine_distance(s,pr)-cosine_distance(l,pr) for s,pr,l in zip(v['structured_stress_'+o],v['preserve_'+o],v['lexical_'+o])])
            errors.append(abs(old-r['effect_'+o]))
    counts[ds]=len(files)
assert max(errors)<1e-6
runtime=json.loads((P/'runtime.json').read_text())
assert runtime['plan_sha256']==hashlib.sha256((P/'plan.json').read_bytes()).hexdigest()
assert runtime['script_sha256']==hashlib.sha256(Path(__file__).with_name('run.py').read_bytes()).hexdigest()
if not a.smoke:(P/'item_results.jsonl').write_text(''.join(f.read_text().strip().replace('\n','')+'\n' for ds in plan['datasets'] for f in sorted((P/'results'/ds).glob('*.json'))))
if a.smoke:assert (P/'SMOKE_PASS.json').is_file()
result=dict(passed=True,counts=counts,invalid_stress_responses=invalid,legacy_metric_max_error=max(errors))
(P/('smoke_validation.json' if a.smoke else 'completion_audit.json')).write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
