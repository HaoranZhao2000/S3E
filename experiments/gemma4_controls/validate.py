#!/usr/bin/env python3
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
P=ROOT/'outputs/followup/gemma4_controls'
sys.path.insert(0,str(ROOT/'scripts'))
from export_s3e_paired_excess_instability import cosine_distance
p=argparse.ArgumentParser();p.add_argument('case');p.add_argument('--smoke',action='store_true');a=p.parse_args()
manifest=json.loads((P/'manifest.json').read_text());folder=P/a.case;plan=json.loads((folder/'plan.json').read_text())
runtime=json.loads((folder/'runtime.json').read_text())
assert runtime['plan_sha256']==hashlib.sha256((folder/'plan.json').read_bytes()).hexdigest()
assert runtime['script_sha256']==manifest['base_runner_sha256']
counts={};invalid={};errors=[];parity=[];output=[]
for ds,info in plan['datasets'].items():
    src=Path(info['path']);assert hashlib.sha256(src.read_bytes()).hexdigest()==info['sha256']
    inputs={r['subset_id']:r for r in map(json.loads,src.read_text().splitlines())}
    ids=sorted(inputs)[:2] if a.smoke else sorted(inputs)
    files=sorted((folder/('smoke' if a.smoke else 'results')/ds).glob('*.json'))
    assert {f.stem for f in files}==set(ids)
    counts[ds]=len(ids);invalid[ds]=0
    for f in files:
        r=json.loads(f.read_text());inp=inputs[r['subset_id']];v=np.load(f.with_suffix('.npz'));output.append(r)
        assert len(v.files)==6 and all(v[k].shape==(24,3840) and np.isfinite(v[k]).all() for k in v.files)
        fields={'positive':'positive_caption','stress':'stress_caption','preserve':'preserve_caption','lexical_control':'lexical_control_caption'}
        for name,c in plan['conditions'].items():
            prompt=plan['template'].format(caption_A=inp[fields[c['caption_A']]],caption_B=inp[fields[c['caption_B']]])
            assert hashlib.sha256(prompt.encode()).hexdigest()==r['details'][name]['prompt_sha256']
        assert r['strict_correct']==all(r['details']['structured_stress_'+o]['correct'] for o in ['original','swapped'])
        for o in ['original','swapped']:
            d=r['details']['structured_stress_'+o]
            assert d['correct']==(d['greedy_response'] in (['A','A.'] if o=='original' else ['B','B.']))
            invalid[ds]+=int(d['greedy_response'] not in ['A','B','A.','B.'])
            old=np.mean([cosine_distance(s,pr)-cosine_distance(l,pr) for s,pr,l in zip(v['structured_stress_'+o],v['preserve_'+o],v['lexical_'+o])])
            errors.append(abs(old-r['effect_'+o]))
        assert abs(r['effect_balanced']-(r['effect_original']+r['effect_swapped'])/2)<1e-15
        if a.case=='aligned_smoke':
            old=json.loads((Path(manifest['base'])/'results'/ds/f.name).read_text())
            assert r['details']==old['details'] and r['strict_correct']==old['strict_correct']
            parity.extend(abs(r[k]-old[k]) for k in ['effect_original','effect_swapped','effect_balanced'])
    if not a.smoke:assert (folder/'COMPLETE.json').exists()
assert max(errors)<1e-6
if parity:assert max(parity)<1e-6
result=dict(passed=True,counts=counts,invalid_stress_responses=invalid,metric_max_error=max(errors),aligned_parity_max_error=max(parity) if parity else None)
(folder/('SMOKE_VALIDATED.json' if a.smoke else 'AUDIT_COMPLETE.json')).write_text(json.dumps(result,indent=2)+'\n')
if not a.smoke:(folder/'item_results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in output))
print(json.dumps(result),flush=True)
