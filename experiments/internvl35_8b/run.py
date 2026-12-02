#!/usr/bin/env python3
"""NEW-INTERNVL35: frozen newer-checkpoint diagnostic; no prior-model correctness filtering."""
import argparse, collections, hashlib, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / 'outputs/followup/internvl35_8b'
MODEL = 'OpenGVLab/InternVL3_5-8B-HF'
REV = '741a7d03020411e666c6109218ab71e08151ef86'
LAYERS = list(range(18, 36))  # Zero-based decoder BLOCK OUTPUTS, as in legacy hooks.

def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)

def digest(data):
    return hashlib.sha256(data).hexdigest()

def freeze():
    reference = json.loads((ROOT/'experiments/checkpoints/frozen_protocol.json').read_text())
    conditions = reference['conditions']
    plan = dict(model=MODEL, revision=REV, layers=LAYERS, layer_convention='zero-based decoder block outputs before final norm',
                template=reference['template'], conditions=conditions, seed=42,
                thinking='native direct-answer template; no R1 reasoning system prompt', dtype='bfloat16', quantization=None, datasets={},
                metric='mean_layer[d(stress,preserve)-d(lexical,preserve)], separately per order and balanced',
                correctness='fresh greedy A/B response in both stress orders; forced A/B logit classification saved separately',
                inference='native processor config:448px,crop_to_patches=False; sdpa; no KV cache for extraction',
                bootstrap='5000 cluster resamples; SugarCrepe image_id; Winoground original pair_id; seed42',
                selection='SugarCrepe proportional stress-type strata, SHA256(seed42:subset_id) ranking, N1000; all800 Winoground')
    for ds in ['winoground', 'sugarcrepe']:
        path = ROOT / f'data/s3e/aaai_public/frozen_by_dataset/{ds}/s3e_aaai_{ds}_seed42.jsonl'
        rows = [json.loads(x) for x in path.read_text().splitlines() if x]
        if ds == 'sugarcrepe':
            cells = collections.defaultdict(list)
            for r in rows: cells[r['stress_type']].append(r)
            q = {k:1000*len(v)/len(rows) for k,v in cells.items()}
            counts = {k:int(v) for k,v in q.items()}
            for k in sorted(q, key=lambda k: (-(q[k]-counts[k]),k))[:1000-sum(counts.values())]: counts[k] += 1
            rows = [r for k,v in sorted(cells.items()) for r in sorted(v,key=lambda r:digest(('42:'+r['subset_id']).encode()))[:counts[k]]]
        rows = sorted(rows, key=lambda r:r['subset_id'])
        for r in rows:
            assert (ROOT/r['image_path']).is_file()
            assert all(r[k] for k in ['positive_caption','stress_caption','preserve_caption','lexical_control_caption'])
        dest = PKG / 'inputs' / (ds+'.jsonl'); dest.parent.mkdir(parents=True,exist_ok=True)
        body = ''.join(json.dumps(r,sort_keys=True)+'\n' for r in rows)
        if dest.exists(): assert dest.read_text() == body
        else: dest.write_text(body)
        plan['datasets'][ds] = dict(n=len(rows), path=str(dest), sha256=digest(body.encode()),
                                    original_sha256=digest(path.read_bytes()), strata=dict(collections.Counter(r['stress_type'] for r in rows)))
    e14 = json.loads((ROOT/'experiments/checkpoints/frozen_protocol.json').read_text())
    for ds,spec in plan['datasets'].items():
        assert spec['sha256']==e14['datasets'][ds]['sha256'], 'E14/E15 samples must match exactly'
    path = PKG/'plan.json'
    if path.exists(): assert json.loads(path.read_text()) == plan
    else: save(path, plan)
    return plan

def summarize(plan):
    result = {}
    for ds, spec in plan['datasets'].items():
        rows = [json.loads(x.read_text()) for x in sorted((PKG/'results'/ds).glob('*.json'))]
        assert len(rows)==spec['n'] and len({r['subset_id'] for r in rows})==spec['n']
        result[ds] = dict(n_total=len(rows), n_strict=sum(r['strict_correct'] for r in rows), groups={})
        for group in ['all','strict_correct']:
            selected = [r for r in rows if group=='all' or r['strict_correct']]
            clusters = collections.defaultdict(list)
            for r in selected: clusters[str(r['cluster'])].append([r['effect_original'],r['effect_swapped'],r['effect_balanced']])
            sums = np.array([np.sum(v,axis=0) for v in clusters.values()]); ns=np.array([len(v) for v in clusters.values()])
            if len(ns)==0: continue
            rng=np.random.default_rng(42); boot=[]
            for _ in range(5000):
                ix=rng.integers(0,len(ns),len(ns));boot.append(sums[ix].sum(axis=0)/ns[ix].sum())
            result[ds]['groups'][group]=dict(n=len(selected), n_clusters=len(ns),
                mean=(sums.sum(axis=0)/ns.sum()).tolist(), ci95=np.quantile(boot,[.025,.975],axis=0).tolist(),
                order=['original','swapped','balanced'])
    save(PKG/'summary.json',result)
    print(json.dumps(result),flush=True)

def run(plan, smoke):
    import torch, transformers
    from PIL import Image
    from transformers import AutoProcessor, InternVLForConditionalGeneration
    torch.set_num_threads(8); torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    from huggingface_hub import snapshot_download
    model_path = Path(snapshot_download(MODEL, revision=REV))
    assert (model_path/'model.safetensors.index.json').is_file(), 'Download incomplete'
    processor=AutoProcessor.from_pretrained(model_path, local_files_only=True)
    model=InternVLForConditionalGeneration.from_pretrained(model_path, dtype=torch.bfloat16, device_map='cuda', attn_implementation='sdpa',local_files_only=True).eval()
    blocks=model.model.language_model.layers
    assert len(blocks)==36 and model.config.text_config.hidden_size==4096
    assert processor.image_processor.crop_to_patches is False, 'Native image preprocessing changed'
    tok=processor.tokenizer
    token_ids={s:tok.encode(s,add_special_tokens=False) for s in [' A',' B','A','B']}
    assert all(len(v)==1 for v in token_ids.values())
    save(PKG/'runtime.json',dict(transformers=transformers.__version__,torch=torch.__version__,gpu=torch.cuda.get_device_name(),tokens=token_ids,
        model_revision=REV,plan_sha256=digest((PKG/'plan.json').read_bytes()),script_sha256=digest(Path(__file__).read_bytes()),model_class=type(model).__name__,processor_class=type(processor).__name__,image_processor_config=processor.image_processor.to_dict()))
    captured={}
    def hook(i):
        def capture(module,args,out):
            x=out[0] if isinstance(out,(tuple,list)) else out
            captured[i]=x[0,-1].detach().float().cpu().numpy().copy()
        return capture
    handles=[blocks[i].register_forward_hook(hook(i)) for i in LAYERS]
    field={'positive':'positive_caption','stress':'stress_caption','preserve':'preserve_caption','lexical_control':'lexical_control_caption'}
    start=time.time();done=0;smoke_rows=[]
    for ds,spec in plan['datasets'].items():
        rows=[json.loads(x) for x in Path(spec['path']).read_text().splitlines()]
        if smoke: rows=rows[:2]
        outdir=PKG/('smoke' if smoke else 'results')/ds;outdir.mkdir(parents=True,exist_ok=True)
        for r in rows:
            target=outdir/(r['subset_id']+'.json')
            if target.exists():
                assert target.with_suffix('.npz').is_file()
                done+=1;continue
            image=Image.open(ROOT/r['image_path']).convert('RGB'); vectors={}; details={}
            for name,cfg in plan['conditions'].items():
                text=plan['template'].format(caption_A=r[field[cfg['caption_A']]],caption_B=r[field[cfg['caption_B']]])
                messages=[{'role':'user','content':[{'type':'image','image':image},{'type':'text','text':text}]}]
                inputs=processor.apply_chat_template(messages,tokenize=True,return_dict=True,return_tensors='pt',add_generation_prompt=True).to('cuda')
                captured.clear()
                with torch.inference_mode(): output=model(**inputs,use_cache=False,logits_to_keep=1)
                logits=output.logits[0,-1].float(); top=int(logits.argmax()); first=tok.decode([top]).strip()
                assert set(captured)==set(LAYERS)
                vectors[name]=np.stack([captured[i] for i in LAYERS]);assert np.isfinite(vectors[name]).all()
                det=dict(prompt_sha256=digest(text.encode()),input_length=inputs['input_ids'].shape[-1],top_token=top,top_text=tok.decode([top]),
                    spaced_margin=float(logits[token_ids[' A'][0]]-logits[token_ids[' B'][0]]),bare_margin=float(logits[token_ids['A'][0]]-logits[token_ids['B'][0]]))
                # Only stress conditions have an independently correct answer.
                if name.startswith('structured_stress'):
                    if first not in ['A','B']:
                        with torch.inference_mode(): gen=model.generate(**inputs,max_new_tokens=4,do_sample=False,use_cache=True)
                        first=tok.decode(gen[0,inputs['input_ids'].shape[-1]:],skip_special_tokens=True).strip()
                    det['greedy_response']=first;det['correct']=first in (['A','A.'] if name.endswith('original') else ['B','B.'])
                details[name]=det
                if smoke and not smoke_rows:
                    # Repeated inference checks deterministic extraction with and without hidden-state collection.
                    old=vectors[name].copy()
                    with torch.inference_mode(): repeat=model(**inputs,use_cache=False,logits_to_keep=1,output_hidden_states=True)
                    assert torch.equal(output.logits,repeat.logits), 'Repeated logits differ'
                    assert np.array_equal(old,np.stack([captured[i] for i in LAYERS]))
                    assert len(repeat.hidden_states)==37
                    first_layer=LAYERS[0]
                    assert np.array_equal(old[0],repeat.hidden_states[first_layer+1][0,-1].float().cpu().numpy()), 'Decoder block indexing differs'
                    for h in handles:h.remove()
                    with torch.inference_mode():unhooked=model(**inputs,use_cache=False,logits_to_keep=1)
                    assert torch.equal(output.logits,unhooked.logits), 'Hooks altered output'
                    del unhooked
                    handles=[blocks[i].register_forward_hook(hook(i)) for i in LAYERS]
                    smoke_rows.append(dict(unhooked_logits_exact=True,decoder_index_verified=True,repeated_logits_exact=True,repeated_vectors_exact=True,prompt_suffix=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)[-120:]))
                    del repeat
                del output,logits,inputs
            def dist(a,b):
                a=vectors[a];b=vectors[b]
                return 1-(a*b).sum(axis=1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))
            effects={o:float((dist('structured_stress_'+o,'preserve_'+o)-dist('lexical_'+o,'preserve_'+o)).mean()) for o in ['original','swapped']}
            rec=dict(subset_id=r['subset_id'],source=ds,stress_type=r['stress_type'],image_id=r['image_id'],
                     cluster=r['metadata']['pair_id'] if ds=='winoground' else r['image_id'],
                     strict_correct=all(details['structured_stress_'+o]['correct'] for o in ['original','swapped']),
                     effect_original=effects['original'],effect_swapped=effects['swapped'],effect_balanced=sum(effects.values())/2,details=details)
            np.savez_compressed(target.with_suffix('.npz'),**vectors)
            save(target,rec);done+=1
            print(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {ds} completed={done} item={r["subset_id"]} elapsed_s={time.time()-start:.1f}',flush=True)
    for h in handles: h.remove()
    if smoke:
        if smoke_rows:
            save(PKG/'SMOKE_PASS.json',dict(checks=smoke_rows,items=done,max_gpu_bytes=torch.cuda.max_memory_allocated()))
        else:
            assert (PKG/'SMOKE_PASS.json').is_file(), 'Cached smoke requires prior validation'
    else:
        summarize(plan);save(PKG/'COMPLETE.json',dict(items=done,elapsed_seconds=time.time()-start))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--summarize',action='store_true');a=p.parse_args()
    plan=freeze()
    if a.prepare: print(json.dumps(plan,indent=2))
    elif a.summarize:summarize(plan)
    else:run(plan,a.smoke)
