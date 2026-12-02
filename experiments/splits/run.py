#!/usr/bin/env python3
"""E13 split replications; E9/E10 intervention arithmetic and actual-delta gradients."""
import argparse, csv, gc, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()


def save(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False))
    tmp.replace(path)


def gradient(base, model, image, prompt, layer, aid, bid, sign):
    import torch
    captured = {}
    module = base.find_transformer_layers(model._model)[base.module_index_for_layer(layer, len(base.find_transformer_layers(model._model)))]
    def hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        h = h.detach().requires_grad_(True)
        captured['h'] = h
        return (h, *out[1:]) if isinstance(out, tuple) else h
    handle = module.register_forward_hook(hook)
    try:
        inputs = base.prepare_model_inputs(model, image, prompt)
        result = model._model(**inputs)
        logits = result.logits[0, -1].float()
        margin = sign * (logits[aid] - logits[bid])
        grad = torch.autograd.grad(margin, captured['h'])[0][0, -1].float().cpu().numpy()
        state = captured['h'][0, -1].detach().float().cpu().numpy()
        return float(margin.detach()), grad, state
    finally: handle.remove()


def observed_forward(base, model, image, prompt, layer, direction, alpha, offset, reference, ref_offset):
    """Observe the existing hook before/after; do not reimplement its BF16 arithmetic.

    The top-level pre-hook installs the after-observer only after the legacy
    function has registered its intervention hook. Hook order is therefore
    before-observer -> legacy intervention -> after-observer.
    """
    module = base.find_transformer_layers(model._model)[base.module_index_for_layer(layer, len(base.find_transformer_layers(model._model)))]
    captured, handles = {}, []
    def before(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        captured['before'] = h[0, -1].detach().float().cpu().numpy().copy()
    def after(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        captured['after'] = h[0, -1].detach().float().cpu().numpy().copy()
    handles.append(module.register_forward_hook(before))
    def install_after(_m, _i):
        handles.append(module.register_forward_hook(after))
    handles.append(model._model.register_forward_pre_hook(install_after))
    try:
        result, audit = base.forward_logits_with_optional_intervention(
            model, image, prompt, layer_id=layer, direction=direction, alpha=alpha,
            projection_offset=offset, energy_match_reference_direction=reference,
            energy_match_reference_projection_offset=ref_offset, preserve_residual_norm=True)
        return result['logits'], audit, captured['before'], captured['after']
    finally:
        for handle in handles: handle.remove()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo-root', type=Path, required=True)
    p.add_argument('--legacy-output', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--smoke-items', type=int, default=0)
    p.add_argument('--prepare-only', action='store_true')
    a = p.parse_args()
    os.chdir(a.repo_root)
    sys.path.insert(0, str(a.repo_root)); sys.path.insert(0, str(a.repo_root/'scripts'))
    import run_s3e_e5_layer_direction_intervention as base
    from compute_e5_local_readout_axes import split_records, normalize, orthogonal_residual
    from e5_order_direction_estimators import paired_residual_mean_aware_bundle
    a.output.mkdir(parents=True, exist_ok=True)
    legacy = json.loads((a.legacy_output/'local_readout_run_manifest.json').read_text())
    cfg = base.read_config(Path(legacy['config']))
    layer = legacy['target_layer']; axespath = Path(legacy['axes'])
    axes = dict(np.load(axespath))
    assert json.loads((axespath.parent/'local_readout_axes_audit.json').read_text())['target_layer'] == layer
    rows = base.attach_resolved_image_paths(base.load_jsonl(Path(cfg['subset_path'])), cfg)
    behavior = base.load_jsonl(Path(cfg['e1_behavior_path']))
    base.validate_subset_behavior_alignment(rows, behavior, True)
    labels = {str(r['subset_id']):r for r in base.create_behavior_pair_labels(behavior)}
    strict = [{**r, **labels[str(r['subset_id'])]} for r in rows if str(r['subset_id']) in labels and labels[str(r['subset_id'])]['behavior_group']=='strict_correct']
    split_seed = int(cfg['heldout_split']['seed'])
    discovery, evaluation = split_records(strict, seed=split_seed, discovery_fraction=.8, group_key='image_id')
    selected = base.deterministic_stratified_sample(evaluation,500,split_seed,('stress_type',)) if len(evaluation)>500 else evaluation
    selected = sorted(selected, key=lambda r:str(r['subset_id']))
    with open(a.legacy_output/'intervention_sample_manifest.csv') as f: oldids={r['subset_id'] for r in csv.DictReader(f)}
    assert {str(r['subset_id']) for r in selected} == oldids, 'Evaluation cohort changed'
    frozenfiles = [Path(legacy['config']), axespath, axespath.parent/'local_readout_axes_audit.json', Path(cfg['subset_path']), Path(cfg['e1_behavior_path']), a.legacy_output/'intervention_sample_manifest.csv']
    frozenfiles += [a.repo_root/'scripts'/name for name in ['run_s3e_e5_layer_direction_intervention.py','compute_e5_local_readout_axes.py','e5_order_direction_estimators.py']]
    frozen = {str(x):sha(x) for x in frozenfiles}
    protocol = dict(version=2, layer=layer, model=cfg['model'], seed=split_seed, random_seed=42, discovery_fraction=.8,
        alphas=[0,.25,.5,.75,1], norm_restore=True, random_directions=3,
        evaluation_ids=[str(r['subset_id']) for r in selected], inputs=frozen,
        smoke_items=a.smoke_items, runner_sha256=sha(Path(__file__)),
        energy_matching='same pre-restoration coefficient magnitude; actual movement recorded separately')
    manifest = a.output/'protocol.json'
    if manifest.exists(): assert json.loads(manifest.read_text())==protocol, 'Protocol differs; use a new output directory'
    else: save(manifest,protocol)
    cache = a.output/'directions.npz'
    if cache.exists(): packed=dict(np.load(cache))
    else:
        print('Preparing discovery directions from final E4 cache', flush=True)
        vectors, metadata = base.load_e4_vectors(cfg)
        dirs, _, centers, audit = paired_residual_mean_aware_bundle(vectors,metadata,{str(r['subset_id']) for r in discovery},layer)
        assert abs(float(normalize(dirs['stress_pc1']) @ normalize(axes['stress_axis']))) > 1-1e-5
        packed={'stress_raw':normalize(dirs['stress_pc1']), 'stress_orth':normalize(axes['stress_orthogonal_readout'])}
        controls={'preserve_raw':normalize(dirs['preserve_pc1']), 'lexical_raw':normalize(dirs['lexical_pc1'])}
        rng=np.random.default_rng(42)
        controls.update({f'random{i}_raw':normalize(rng.normal(size=len(packed['stress_raw'])).astype(np.float32)) for i in range(3)})
        packed.update(controls); projection_audit={}
        for name,v in controls.items():
            projected, ratio, rank=orthogonal_residual(v,[axes['readout_original'],axes['readout_swapped']])
            packed[name.replace('_raw','_orth')]=projected
            projection_audit[name]=dict(retained_norm=ratio,rank=rank)
        recomputed,_,_=orthogonal_residual(packed['stress_raw'],[axes['readout_original'],axes['readout_swapped']])
        assert abs(float(recomputed@packed['stress_orth']))>1-1e-5
        for name,v in packed.items():
            if name.endswith('_orth'):
                assert max(abs(float(v@normalize(axes[k]))) for k in ['readout_original','readout_swapped'])<1e-5
        for order in ['original','swapped']:
            packed['center_'+order]=centers[order]
            packed['readout_'+order]=normalize(axes['readout_'+order])
        np.savez(cache,**packed)
        save(a.output/'direction_audit.json',dict(estimator=audit,projection=projection_audit))
        del vectors,metadata; gc.collect()
    if a.prepare_only: return
    if a.smoke_items: selected=selected[:a.smoke_items]
    enriched,_=base.enrich_missing_controls(selected,cfg)
    prompts=[r for r in base.build_condition_rows(enriched,cfg) if r['condition_name'] in ['structured_stress_original','structured_stress_swapped']]
    prompts.sort(key=lambda r:(str(r['subset_id']),r['condition_name']))
    assert len(prompts)==2*len(selected)
    print(f'Loading model; {len(prompts)} prompts, 13 directions, 5 alpha values',flush=True)
    model=base.resolve_generative_model(dict(cfg['model'])); model.load(); model._model.eval()
    for param in model._model.parameters(): param.requires_grad_(False)
    aid,bid,warning=base.ab_token_ids(model)
    assert aid is not None and bid is not None,warning
    import torch
    assert torch.cuda.is_available()
    completed_dir=a.output/'prompts'; completed_dir.mkdir(exist_ok=True)
    start=time.time(); done=0
    for index,row in enumerate(prompts):
        key=hashlib.sha256((str(row['subset_id'])+'|'+row['condition_name']).encode()).hexdigest()[:24]
        target=completed_dir/(key+'.json')
        if target.exists(): continue
        order='original' if row['condition_name'].endswith('_original') else 'swapped'
        image=base.load_image(row['image_path']); prompt=str(row['prompt_text']); sign=1 if row['expected_choice']=='A' else -1
        baseline,g,h=gradient(base,model,image,prompt,layer,aid,bid,sign)
        assert np.isfinite(g).all() and np.linalg.norm(g)>0
        center=packed['center_'+order]; q=packed['stress_orth']; qoffset=float(center@q)
        directionnames=['stress_raw','stress_orth','preserve_raw','lexical_raw']+[f'random{i}_raw' for i in range(3)]+['preserve_orth','lexical_orth']+[f'random{i}_orth' for i in range(3)]+['local_readout']
        results=[]; checks=[]; deltas=[]
        for name in directionnames:
            v=packed['readout_'+order] if name=='local_readout' else packed[name]
            ref=None if name.startswith('stress_') or name=='local_readout' else q
            offset=float(center@v)
            for alpha in protocol['alphas']:
                if alpha==0:
                    if name==directionnames[0]:
                        logits,audit,before,after=observed_forward(base,model,image,prompt,layer,v,alpha,offset,ref,qoffset)
                        actual=sign*float(logits[aid]-logits[bid])
                        assert np.array_equal(before,after) and np.array_equal(before,h), 'No-op state mismatch'
                        assert abs(actual-baseline)<1e-5, 'Gradient/inference baseline mismatch'
                    actual=baseline; delta=np.zeros_like(h); audit={}; before=h; after=h
                else:
                    logits,audit,before,after=observed_forward(base,model,image,prompt,layer,v,alpha,offset,ref,qoffset)
                    assert np.array_equal(before,h), 'Baseline state changed across interventions'
                    actual=sign*float(logits[aid]-logits[bid]); delta=before-after
                deltas.append(delta.copy())
                damage=baseline-actual; predicted=float(g.astype(np.float64)@delta.astype(np.float64))
                assert np.isfinite([actual,predicted,float(np.linalg.norm(delta))]).all()
                results.append(dict(direction=name,alpha=alpha,baseline_margin=baseline,intervened_margin=actual,
                    margin_damage=damage,first_order_prediction=predicted,nonlinear_residual=damage-predicted,
                    actual_movement_norm=float(np.linalg.norm(delta)),gradient_norm=float(np.linalg.norm(g)),
                    norm_before=float(np.linalg.norm(before)),norm_after=float(np.linalg.norm(after)),audit=audit))
                # Same function, independently called without observation, checks hook instrumentation.
                if a.smoke_items and alpha==1 and name in ['stress_orth','preserve_raw','preserve_orth']:
                    independent,_=base.forward_logits_with_optional_intervention(model,image,prompt,layer_id=layer,direction=v,alpha=alpha,projection_offset=offset,energy_match_reference_direction=ref,energy_match_reference_projection_offset=qoffset,preserve_residual_norm=True)
                    assert np.array_equal(logits,independent['logits']), 'Observer changed legacy forward'
                    checks.append(dict(direction=name,legacy_function_exact=True))
        # Persist gradient and actual baseline, enabling independent dot-product sanity checks.
        np.savez(completed_dir/(key+'.npz'),gradient=g,baseline_state=h,actual_deltas=np.stack(deltas))
        save(target,dict(subset_id=row['subset_id'],image_id=row.get('image_id'),stress_type=row.get('stress_type'),order=order,
            expected_choice=row['expected_choice'],results=results,checks=checks))
        done+=1
        elapsed=time.time()-start
        status=dict(completed=len(list(completed_dir.glob('*.json'))),total=len(prompts),elapsed_seconds=elapsed,
                    seconds_per_new_prompt=elapsed/done,peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3)
        save(a.output/'progress.json',status)
        print(json.dumps(status),flush=True)
    save(a.output/'COMPLETE.json',dict(prompts=len(prompts),rows_per_prompt=65,smoke=bool(a.smoke_items),completed_at=time.time()))

if __name__=='__main__': main()
