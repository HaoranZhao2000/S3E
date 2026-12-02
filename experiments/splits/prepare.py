"""CPU-only preparation: discovery-only layer selection and frozen split manifests."""
import copy, csv, hashlib, json, os, sys
from pathlib import Path
import yaml
ROOT=Path(__file__).resolve().parents[2];REPO=ROOT;PKG=ROOT/'outputs/followup/splits'
os.chdir(REPO);sys.path.insert(0,str(REPO));sys.path.insert(0,str(REPO/'scripts'))
import run_s3e_e5_layer_direction_intervention as base
from compute_e5_local_readout_axes import split_records
from run_s3e_e4_layer_direction_structure import layerwise_metrics,peak_layer_summary

def freeze(path,text):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():assert path.read_text()==text,str(path)
    else:path.write_text(text)
def save(path,obj):freeze(path,json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')
legacy=ROOT/'outputs/paper/sugarcrepe/models/qwen3vl_8b/e5_heldout_order_direction_audit/qwen3vl_8b/paired_residual_mean_aware_image_id_energy_matched/local_readout_orthogonal'
original=json.loads((legacy/'local_readout_run_manifest.json').read_text())
cfg=base.read_config(Path(original['config']))
for key in ['subset_path','e1_behavior_path','e4_output_dir','e3_output_dir']:
    if key in cfg and not Path(cfg[key]).is_absolute():cfg[key]=str(REPO/cfg[key])
records=base.attach_resolved_image_paths(base.load_jsonl(Path(cfg['subset_path'])),cfg)
behavior=base.load_jsonl(Path(cfg['e1_behavior_path']));base.validate_subset_behavior_alignment(records,behavior,True)
labels={str(r['subset_id']):r for r in base.create_behavior_pair_labels(behavior)}
strict=[{**r,**labels[str(r['subset_id'])]} for r in records if labels[str(r['subset_id'])]['behavior_group']=='strict_correct']
vectors,metadata=base.load_e4_vectors(cfg)
with (legacy/'intervention_sample_manifest.csv').open() as f:legacy_ids={r['subset_id'] for r in csv.DictReader(f)}
selection=[]
for seed in [42,43,44,45]:
    disc,evaluate=split_records(strict,seed=seed,discovery_fraction=.8,group_key='image_id')
    d_ids={str(r['subset_id']) for r in disc};e_all={str(r['subset_id']) for r in evaluate}
    d_images={str(r['image_id']) for r in disc};e_images={str(r['image_id']) for r in evaluate}
    assert not (d_ids&e_all) and not (d_images&e_images)
    layer_records=base.deterministic_stratified_sample(disc,512,seed,('stress_type',)) if len(disc)>512 else disc
    layer_ids={str(r['subset_id']) for r in layer_records}
    candidates=[int(v) for v in cfg['heldout_split']['candidate_layers']];assert candidates==[23,31,32]
    layer_meta=[r for r in metadata if str(r['subset_id']) in layer_ids and int(r['layer_id']) in candidates]
    metrics=layerwise_metrics(vectors,layer_meta,layer_records,'behavior_group','behavior_group')
    peak=peak_layer_summary(metrics,'strict_correct')[0];layer=int(peak['peak_combined_layer'])
    chosen=base.deterministic_stratified_sample(evaluate,500,seed,('stress_type',)) if len(evaluate)>500 else evaluate
    chosen=sorted(chosen,key=lambda r:str(r['subset_id']));assert len(chosen)==500
    manifest=dict(seed=seed,target_layer=layer,candidates=candidates,layer_metrics=metrics,peak=peak,
        discovery_ids=sorted(d_ids),layer_and_gradient_discovery_ids=sorted(layer_ids),evaluation_ids=[str(r['subset_id']) for r in chosen],
        discovery_images=len(d_images),evaluation_images_available=len(e_images),evaluation_items_available=len(evaluate),image_overlap=0)
    selection.append(dict(seed=seed,target_layer=layer,discovery_items=len(disc),evaluation_items_available=len(evaluate)))
    if seed==42:
        assert layer==int(original['target_layer'])==32
        assert set(manifest['evaluation_ids'])==legacy_ids
        save(PKG/'seed42_selection_parity.json',dict(passed=True,selected_layer=layer,exact_evaluation_id_match=True,items=500))
        continue
    out=PKG/f'seed{seed}';save(out/'split_manifest.json',manifest)
    runtime=copy.deepcopy(cfg);runtime['output_dir']=str(out/'unused_reference');runtime['seed']=42
    runtime['heldout_split'].update(seed=seed,split_unit='image_id',direction_estimator='paired_residual_mean_aware',isolated_output_acknowledged=True)
    runtime['heldout_split'].pop('fixed_target_layer',None)
    runtime['intervention'].update(primary_target_layer=layer,secondary_target_layers=[],control_layers=[],alpha_values=[0,.25,.5,.75,1],preserve_residual_norm=True,n_random_directions=3,batch_size=1)
    runtime['reports']={'write_markdown_report':True,'write_latex_tables':False,'write_plots':False}
    config=out/'config.yaml';freeze(config,yaml.safe_dump(runtime,sort_keys=False))
    save(out/'local_readout_run_manifest.json',dict(config=str(config),axes=str(out/'axes/local_readout_axes.npz'),target_layer=layer,split_unit='image_id',random_directions=3,seed=seed))
    freeze(out/'intervention_sample_manifest.csv','subset_id\n'+''.join(s+'\n' for s in manifest['evaluation_ids']))
sources=[Path(original['config']),Path(cfg['subset_path']),Path(cfg['e1_behavior_path'])]+[REPO/'scripts'/n for n in ['run_s3e_e5_layer_direction_intervention.py','run_s3e_e5_heldout_direction_intervention.py','run_s3e_e4_layer_direction_structure.py','compute_e5_local_readout_axes.py','e5_order_direction_estimators.py']]
save(PKG/'PREPARED.json',dict(status='COMPLETE',selection=selection,hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}))
print(json.dumps(selection,indent=2),flush=True)
