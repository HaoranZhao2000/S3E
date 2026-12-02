#!/usr/bin/env python3
"""Freeze Gemma4 blank/five-shuffle controls on exactly the E14 source items."""
import copy,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'outputs/followup/gemma4_12b'
P=ROOT/'outputs/followup/gemma4_controls'
sys.path.insert(0,str(ROOT/'release_tools'))
from build_aaai_extension_subset import build_blank_image,build_shuffled_image
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def freeze(path,body):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():assert path.read_text()==body,str(path)
    else:path.write_text(body)
def js(path,obj):freeze(path,json.dumps(obj,sort_keys=True,indent=2)+'\n')
old=json.loads((BASE/'plan.json').read_text())
assert json.loads((BASE/'completion_audit.json').read_text())['passed']
assert sha(ROOT/'experiments/gemma4_12b/run.py')==json.loads((BASE/'runtime.json').read_text())['script_sha256']
allrows={};selected={}
for ds,spec in old['datasets'].items():
    path=ROOT/f'data/s3e/aaai_public/frozen_by_dataset/{ds}/s3e_aaai_{ds}_seed42.jsonl'
    assert sha(path)==spec['original_sha256']
    allrows[ds]=[json.loads(s) for s in path.read_text().splitlines()]
    src=Path(spec['path']);assert sha(src)==spec['sha256']
    selected[ds]={r['subset_id']:r for r in map(json.loads,src.read_text().splitlines())}
jobs=[]
for name in ['aligned_smoke','blank']+[f'shuffle{s}' for s in range(43,48)]:
    folder=P/name;folder.mkdir(parents=True,exist_ok=True)
    assert cache.resolve()==(BASE/'hf_cache').resolve()
    plan=copy.deepcopy(old);plan['datasets']={};audits={}
    plan['control_case']=name
    plan['correctness']='For replaced images, inherited strict_correct field means ORIGINAL-ANSWER RETENTION in both orders, not independently annotated replacement-image correctness.'
    plan['baseline']=str(BASE)
    for ds in old['datasets']:
        ids=set(selected[ds]);canonical={r['subset_id']:r for r in allrows[ds]}
        targetclusters={r['image_id']:str(r['metadata']['pair_id'] if ds=='winoground' else r['image_id']) for r in allrows[ds]}
        if name=='aligned_smoke':rows=list(selected[ds].values());audit={'mode':'aligned_parity'}
        elif name=='blank':rows,audit=build_blank_image(allrows[ds],ids,blank_image_path=P/'inputs/neutral_gray_336.png',blank_size=336)
        else:
            rows,audit=build_shuffled_image(allrows[ds],ids,seed=int(name[7:]))
            assert audit['derangement_has_no_fixed_points']
        rows=sorted(rows,key=lambda r:r['subset_id']);assert {r['subset_id'] for r in rows}==ids
        mappings=[]
        for r in rows:
            original=canonical[r['subset_id']]
            assert all(r[k]==original[k] for k in ['positive_caption','stress_caption','preserve_caption','lexical_control_caption'])
            assert (ROOT/r['image_path']).is_file()
            mappings.append(dict(subset_id=r['subset_id'],source_image=original['image_id'],target_image=r['image_id'],
                source_cluster=str(original['metadata']['pair_id'] if ds=='winoground' else original['image_id']),
                target_cluster='blank' if name=='blank' else targetclusters[r['image_id']]))
        dest=folder/'inputs'/(ds+'.jsonl');freeze(dest,''.join(json.dumps(r,sort_keys=True)+'\n' for r in rows))
        mapping=folder/'inputs'/(ds+'_mapping.json');js(mapping,mappings)
        plan['datasets'][ds]={**old['datasets'][ds],'path':str(dest),'sha256':sha(dest),'mapping':str(mapping),'mapping_sha256':sha(mapping)}
        audits[ds]=audit
    js(folder/'plan.json',plan);js(folder/'mapping_audit.json',audits)
    if name!='aligned_smoke':jobs.append(name)
manifest=dict(base=str(BASE),base_plan_sha256=sha(BASE/'plan.json'),base_runner_sha256=sha(ROOT/'experiments/gemma4_12b/run.py'),
              cases=jobs,seeds=list(range(43,48)),n_source_items=1800,n_control_items=10800,n_forward_prompts=64800,
              cohorts=['all_aligned_correct','matched_original_answer'],
              inference='same pinned E14 model/environment/processor/template; decoder block outputs24-47',
              metric='aligned minus control preserve-anchored stress-minus-lexical; original/swapped/balanced',
              uncertainty='5000 source-cluster bootstrap draws; shuffle shared source/target cluster-weight sensitivity; equal-seed means with seed resampling',
              caveats=['Repeated shuffle evaluations are not independent source items.','Original-answer retention is not correctness on replaced images.',
                       'Visual modulation is not an independently validated image-side semantic stress measure.','Winoground clusters are original example pairs.'])
js(P/'manifest.json',manifest)
print(json.dumps(manifest,indent=2),flush=True)
