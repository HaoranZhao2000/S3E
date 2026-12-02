#!/usr/bin/env python3
import argparse,csv,json,os,subprocess,sys,time
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('plan',type=Path);p.add_argument('--smoke-only',action='store_true');a=p.parse_args()
a.plan=a.plan.resolve()
plan=json.loads(a.plan.read_text());REPO=Path(plan['repo']);ROOT=Path(plan['root']);PKG=a.plan.parent
os.chdir(REPO);sys.path.insert(0,str(REPO));sys.path.insert(0,str(REPO/'scripts'))
PY=sys.executable
if 'intervention_config' in plan:
 # Legacy registry resolves the alias before model_name_or_path. Provide an
 # isolated offline cache pointing to the recorded existing snapshot.
 snapshot=Path(plan['model_snapshot']);original=snapshot.parent.parent
 cache=PKG/'gemma_hf_cache'/'hub'/original.name
 cache.mkdir(parents=True,exist_ok=True)
 for part in ['snapshots','blobs']:
  dest=cache/part
  if not dest.exists():dest.symlink_to(original/part,target_is_directory=True)
 (cache/'refs').mkdir(exist_ok=True)
 (cache/'refs/main').write_text(snapshot.name)
 os.environ['HF_HOME']=str(PKG/'gemma_hf_cache')
 os.environ['HUGGINGFACE_HUB_CACHE']=str(PKG/'gemma_hf_cache/hub')
 os.environ['HF_HUB_CACHE']=str(PKG/'gemma_hf_cache/hub')

def save(path,obj):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def call(args):
 print('RUN',*map(str,args),flush=True);subprocess.run([str(v) for v in args],check=True)

def extract(job):
 out=Path(job['output']);out.mkdir(parents=True,exist_ok=True);mark=out/'COMPLETE.json'
 if mark.exists():print('Already complete:',job['name'],flush=True);return
 e4=out/'e4';meta=e4/'decision_state_metadata.jsonl';vec=e4/'decision_state_vectors.npy'
 args=[PY,REPO/'scripts/run_s3e_e4_layer_direction_structure.py','--config',job['config'],'--skip-directional','--skip-random-negative','--overwrite']
 lo,hi=map(int,job['layers'].split('-'));expected=job['n']*6*(hi-lo+1)
 if meta.exists() and vec.exists():
  count=sum(1 for _ in meta.open())
  if count==expected and np.load(vec,mmap_mode='r').shape[0]==expected:args+=['--resume-extraction']
 call(args)
 assert not (e4/'extraction_failures.jsonl').read_text().strip(),'Extraction failures; do not proceed'
 assert sum(1 for _ in meta.open())==expected
 arr=np.load(vec,mmap_mode='r');assert arr.shape[0]==expected
 for start in range(0,len(arr),4096):assert np.isfinite(arr[start:start+4096]).all()
 call([PY,ROOT/'release_tools/compute_public_preserve_anchor_delta_lex.py','--model-dir',e4,'--output-dir',out/'scores','--layers',job.get('export_layers',job['layers']),'--behavior-groups','strict_correct','--bootstrap-iterations','5000','--seed','42'])
 scores=list(csv.DictReader((out/'scores/preserve_anchor_layer_mean_item_scores.csv').open()));assert len(scores)==job['n']
 save(mark,dict(n_items=job['n'],metadata_rows=expected,vector_shape=list(arr.shape),finished_at=time.time()))

extract(plan['smoke'])
old={r['subset_id']:r for r in csv.DictReader(open(plan['smoke']['legacy_scores']))}
new=list(csv.DictReader(open(Path(plan['smoke']['output'])/'scores/preserve_anchor_layer_mean_item_scores.csv')))
error=max(abs(float(row[k])-float(old[row['subset_id']][k])) for row in new for k in ['preserve_anchor_delta_original','preserve_anchor_delta_swapped','preserve_anchor_delta_paired_mean'])
validation=dict(items=len(new),max_absolute_score_difference=error,tolerance=1e-4,passed=error<=1e-4)
save(Path(plan['smoke']['output'])/'validation.json',validation)
assert validation['passed'],validation
print('SMOKE PASS',json.dumps(validation),flush=True)
if a.smoke_only:sys.exit(0)
if 'shuffles' in plan:
 for job in plan['shuffles']:extract(job)
 call([PY,Path(__file__).with_name('summarize_images.py'),a.plan])
else:
 extract(plan['aligned'])
 # Same source implementation, discovery-only selection; no sign-based pass gate.
 target=Path(plan['intervention_output']);mark=target/'PIPELINE_COMPLETE.json'
 if not mark.exists():
  call([PY,REPO/'scripts/run_s3e_e5_order_direction_audit.py','--config',plan['intervention_config'],'--direction-estimator','paired_residual_mean_aware','--split-unit','image_id','--energy-matched-controls','--audit-output-dir',target,'--batch-size','1','--overwrite'])
  raw=target/'intervention_raw.jsonl';counts={};items=set()
  with raw.open() as f:
   for line in f:
    row=json.loads(line);assert row['delta_expected_margin'] is not None
    items.add(row['subset_id']);key=(row['direction_type'],row['condition_name'],float(row['alpha']));counts[key]=counts.get(key,0)+1
  assert items==set(plan['evaluation_ids']) and all(v>=500 and v%500==0 for v in counts.values())
  save(mark,dict(items=len(items),cells=len(counts),finished_at=time.time()))
 for job in plan['controls']:extract(job)
 call([PY,Path(__file__).with_name('summarize_images.py'),a.plan])
save(PKG/(a.plan.stem+'_COMPLETE.json'),dict(status='COMPLETE',finished_at=time.time()))
