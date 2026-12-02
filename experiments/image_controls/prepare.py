#!/usr/bin/env python3
"""Freeze E11 five-shuffle and E12 Gemma experiments without changing old assets."""
import argparse,copy,csv,hashlib,json,sys
from pathlib import Path
import yaml
p=argparse.ArgumentParser()
p.add_argument('model',choices=['qwen3vl_8b','internvl3_8b','gemma3_4b'])
a=p.parse_args()
ROOT=Path(__file__).resolve().parents[2]
REPO=ROOT
PKG=ROOT/'outputs/followup/image_controls'
PKG.mkdir(parents=True,exist_ok=True)
import os
os.chdir(REPO);sys.path.insert(0,str(REPO));sys.path.insert(0,str(REPO/'scripts'));sys.path.insert(0,str(ROOT/'release_tools'))
import run_s3e_e5_layer_direction_intervention as base
from compute_e5_local_readout_axes import split_records
from build_aaai_extension_subset import build_shuffled_image,build_blank_image
ALLPATH=REPO/'data/s3e/aaai_public/frozen_by_dataset/sugarcrepe/s3e_aaai_sugarcrepe_seed42.jsonl'
allrows=base.load_jsonl(ALLPATH);allmap={str(r['subset_id']):r for r in allrows}

def write(path,content):
 path.parent.mkdir(parents=True,exist_ok=True)
 if path.exists():assert path.read_text()==content,f'Frozen file differs: {path}'
 else:path.write_text(content)

def jsonl(path,rows):write(path,''.join(json.dumps(r,sort_keys=True)+'\n' for r in rows))
def cfgwrite(path,cfg):write(path,yaml.safe_dump(cfg,sort_keys=False))
def jwrite(path,obj):write(path,json.dumps(obj,indent=2,sort_keys=True)+'\n')
def abspath(p):return str(Path(p) if Path(p).is_absolute() else REPO/p)

def cleanconfig(path):
 cfg=base.read_config(path)
 for key in ['subset_path','e1_behavior_path','e2b_output_dir','e3_output_dir']:
  if key in cfg:cfg[key]=abspath(cfg[key])
 cfg['reports']={'write_markdown_report':True,'write_latex_tables':False,'write_plots':False}
 cfg['directional_metrics']['enabled']=False;cfg['analysis']['run_directional_correct_only']=False
 cfg['overwrite']=False
 for name,x in cfg['conditions'].items():x['enabled']=not name.startswith('random_negative')
 return cfg

def plan_extract(cfg,records,layers,out,name):
 subset=PKG/'inputs'/(name+'.jsonl');jsonl(subset,records)
 c=copy.deepcopy(cfg);c['subset_path']=str(subset);c['output_dir']=str(out/'e4');c['probe']['layers']=list(layers)
 cfgpath=PKG/'configs'/(name+'.yaml');cfgwrite(cfgpath,c)
 return {'name':name,'config':str(cfgpath),'output':str(out),'layers':f'{min(layers)}-{max(layers)}','n':len(records)}

plans=[]
model=a.model
modelroot=ROOT/'outputs/paper/sugarcrepe/models'/model
extroot=ROOT/'outputs/paper/extensions/sugarcrepe'/model
if model!='gemma3_4b':
 legacy=extroot/'shuffled_image/e4_layer_direction_structure/decision_state_metadata.jsonl'
 ids=set()
 with legacy.open() as f:
  for line in f:ids.add(str(json.loads(line)['subset_id']))
 assert len(ids)==1000
 layers=range(14,28) if model=='internvl3_8b' else range(18,36)
 cfg=cleanconfig(REPO/f'configs/generated/paper/sugarcrepe/{model}/e4.yaml')
 # Existing shuffle seed=42 is for smoke parity only. Five new seeds are fixed prospectively.
 for seed in [43,44,45,46,47]:
  rows,audit=build_shuffled_image(allrows,ids,seed=seed)
  assert {r['subset_id'] for r in rows}==ids and audit['derangement_has_no_fixed_points']
  name=f'E11_{model}_seed{seed}';out=PKG/'results'/name
  jwrite(PKG/'inputs'/(name+'_mapping_audit.json'),audit)
  plans.append(plan_extract(cfg,rows,layers,out,name))
 rows,_=build_shuffled_image(allrows,ids,seed=42);rows=sorted(rows,key=lambda r:r['subset_id'])[:2]
 smoke=plan_extract(cfg,rows,layers,PKG/'results'/f'E11_{model}_smoke',f'E11_{model}_smoke')
 smoke['legacy_scores']=str(extroot/'shuffled_image'/f'preserve_anchor_tophalf_{min(layers)}_{max(layers)}'/'preserve_anchor_layer_mean_item_scores.csv')
 # Export paths differ by host; resolve the existing file read-only.
 if not Path(smoke['legacy_scores']).exists():
  found=list((extroot/'shuffled_image').rglob('preserve_anchor_layer_mean_item_scores.csv'));assert len(found)==1;smoke['legacy_scores']=str(found[0])
 job={'repo':str(REPO),'root':str(ROOT),'model':model,'smoke':smoke,'shuffles':plans,
  'original_subset_sha256':hashlib.sha256(ALLPATH.read_bytes()).hexdigest(),
  'original_shuffle_metadata':str(legacy),'sample_ids':sorted(ids),'seeds':[43,44,45,46,47],
  'aligned_metadata':str(modelroot/'e4_layer_direction_structure'/'decision_state_metadata.jsonl'),
  'aligned_scores':str(modelroot/('preserve_anchor_tophalf_14_27' if model=='internvl3_8b' else 'preserve_anchor_tophalf_18_35')/'preserve_anchor_layer_mean_item_scores.csv')}
 jwrite(PKG/f'E11_{model}_plan.json',job)
else:
 model='gemma3_4b';cfg=cleanconfig(REPO/f'configs/generated/paper/sugarcrepe/{model}/e4.yaml')
 from huggingface_hub import snapshot_download
 snapshots=[Path(snapshot_download('google/gemma-3-4b-it', revision='093f9f388b31de276ce2de164bdc2081324b9767'))]
 cfg['model']['model_name_or_path']=str(snapshots[0]);cfg['model']['model_family']='gemma3'
 labels={r['subset_id']:r for r in base.create_behavior_pair_labels(base.load_jsonl(Path(cfg['e1_behavior_path'])))}
 strict=[{**r,**labels[r['subset_id']]} for r in allrows if labels[r['subset_id']]['behavior_group']=='strict_correct']
 disc,evaluate=split_records(strict,seed=42,discovery_fraction=.8,group_key='image_id')
 disc=base.deterministic_stratified_sample(disc,512,42,('stress_type',));evaluate=base.deterministic_stratified_sample(evaluate,500,42,('stress_type',))
 assert len(disc)==512 and len(evaluate)==500
 assert not ({r['image_id'] for r in disc}&{r['image_id'] for r in evaluate})
 selected=sorted(disc+evaluate,key=lambda r:r['subset_id'])
 aligned=plan_extract(cfg,selected,range(34),PKG/'results/E12_gemma_aligned','E12_gemma_aligned');aligned['export_layers']='17-33'
 small=plan_extract(cfg,selected[:2],range(34),PKG/'results/E12_gemma_smoke','E12_gemma_smoke')
 small['export_layers']='17-33'
 small['legacy_scores']=str(Path(__file__).with_name('gemma_legacy_scores.csv'))
 evalids={r['subset_id'] for r in evaluate}
 shuffled,_=build_shuffled_image(allrows,evalids,seed=42)
 blank,_=build_blank_image(allrows,evalids,blank_image_path=PKG/'inputs/neutral_gray_336.png',blank_size=336)
 controls=[plan_extract(cfg,rows,range(17,34),PKG/'results'/name,name) for name,rows in [('E12_gemma_blank',blank),('E12_gemma_shuffle',shuffled)]]
 e5=base.read_config(REPO/'configs/generated/paper/sugarcrepe/internvl3_8b/e5_heldout.yaml')
 e5['model']=copy.deepcopy(cfg['model']);e5['subset_path']=str(PKG/'inputs/E12_gemma_aligned.jsonl');e5['e1_behavior_path']=cfg['e1_behavior_path'];e5['e4_output_dir']=str(Path(aligned['output'])/'e4');e5['output_dir']=str(PKG/'results/E12_gemma_reference')
 e5['heldout_split'].update(candidate_layers=list(range(34)),split_unit='image_id',layer_selection_discovery_cap=512,discovery_fraction=.8,seed=42,evaluation_cap=500)
 e5['intervention'].update(alpha_values=[0,.25,.5,.75,1],preserve_residual_norm=True,secondary_target_layers=[],control_layers=[],batch_size=1,n_random_directions=3)
 e5['reports']={'write_markdown_report':True,'write_latex_tables':False,'write_plots':False};e5['overwrite']=False
 e5config=PKG/'configs/E12_gemma_intervention.yaml';cfgwrite(e5config,e5)
 jwrite(PKG/'E12_gemma_plan.json',dict(repo=str(REPO),root=str(ROOT),smoke=small,aligned=aligned,controls=controls,intervention_config=str(e5config),intervention_output=str(PKG/'results/E12_gemma_intervention'),
  discovery_ids=[r['subset_id'] for r in disc],evaluation_ids=[r['subset_id'] for r in evaluate],
  model_snapshot=str(snapshots[0]),note='Prospective 512-discovery/500-evaluation subset. All 34 candidate layers selected only on discovery. No selection on effect signs.'))
print('Prepared frozen plans:',a.model,flush=True)
