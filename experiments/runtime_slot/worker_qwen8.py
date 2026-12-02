#!/usr/bin/env python3
import argparse,csv,gc,hashlib,json,os,subprocess,sys,time
from pathlib import Path
import numpy as np
import torch
import transformers
P=Path(__file__).resolve().parent;ROOT=P.parents[1]
os.chdir(ROOT);sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(P)]
from src.models.open_model import OpenModel
from run_s3e_e2b_pairwise_decision_probe import model_forward_logits,ab_token_ids,select_last_logits
from run_s3e_sanity_checks import load_image
from correlation_utils import correlation,summarize_means
def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dist(a,b):return float(1-np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))
p=argparse.ArgumentParser();p.add_argument('model', choices=['qwen3vl_8b']);p.add_argument('--smoke',action='store_true');a=p.parse_args()
plan=json.loads((P/'plans'/(a.model+'.json')).read_text());spec=next(s for s in plan['models'] if s['name']==a.model)
assert sha(plan['source'])==plan['source_sha256'] and sha(spec['scores'])==spec['scores_sha256']
from huggingface_hub import snapshot_download
snapshot = Path(snapshot_download(spec['model_id'], revision=spec['revision']))
records={r['subset_id']:r for r in map(json.loads,Path(plan['source']).read_text().splitlines())}
old={r['subset_id']:r for r in csv.DictReader(open(spec['scores']))}
out=ROOT/'outputs/followup/runtime_slot'/a.model;out.mkdir(parents=True,exist_ok=True)
model_path=out/spec['model_id'].split('/')[-1]
if not model_path.exists():model_path.symlink_to(snapshot,target_is_directory=True)
assert model_path.resolve()==snapshot.resolve()
torch.set_num_threads(8);torch.manual_seed(42)
model=OpenModel(name=a.model,family=spec['family'],size=spec['size'],hf_model_id=str(model_path),device='cuda',dtype='bfloat16',max_new_tokens=4)
model.load();model._model.eval();aid,bid,warn=ab_token_ids(model);assert not warn,warn
tokenizer=getattr(model._processor,'tokenizer',None) or model._tokenizer
band=list(range(18,36)) if spec['family']=='qwen3-vl' else list(range(14,28))
save(out/'runtime_environment.json',dict(torch=torch.__version__,transformers=transformers.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),revision=spec['revision'],model_class=type(model._model).__name__,a_id=aid,b_id=bid,plan_sha256=sha(P/'plans'/(a.model+'.json')),runner_sha256=sha(__file__),attention_implementation=getattr(model._model.config,'_attn_implementation',None)))
def prompts(r):
    ans=[]
    for key in ['stress_caption','preserve_caption','lexical_control_caption']:
        for swapped in [False,True]:
            ca,cb=r['positive_caption'],r[key]
            if swapped:ca,cb=cb,ca
            ans.append(plan['template'].format(caption_A=ca,caption_B=cb))
    return ans
def forward(image,text):
    inputs=model._prepare_inputs(image=image,text=text,add_generation_prompt=True)
    with torch.no_grad():result=model._model(**inputs,output_hidden_states=False)
    return select_last_logits(result)
def diagnostic(image,texts,layers=band):
    vectors=[];logits=[]
    for text in texts:
        lg,st,w=model_forward_logits(model,image,text,layers);assert lg is not None and st is not None,w
        vectors.append(np.stack([st.states[i][-1] for i in layers]));logits.append(lg)
    def d(x,y):return np.array([dist(aa,bb) for aa,bb in zip(vectors[x],vectors[y])])
    effects=[float((d(0,2)-d(4,2)).mean()),float((d(1,3)-d(5,3)).mean())]
    return effects,vectors,logits
# Historical drift is reported, not hidden by changing tolerance. Fresh within-run
# plain/hook equality is the extraction gate; all E15 pairs are recomputed here.
history=[]
for sid in spec['slot_ids'][:2]:
    r=records[sid];im=load_image(str(ROOT/r['image_path']));texts=prompts(r)
    eff,vec,lgs=diagnostic(im,texts)
    for text,lg in zip(texts,lgs):assert np.array_equal(forward(im,text),lg)
    history.append(dict(subset_id=sid,old_margins=[float(old[sid][k]) for k in ['margin_original','margin_swapped']],fresh_margins=[float(l[aid]-l[bid]) for l in lgs[:2]],old_effects=[float(old[sid][k]) for k in ['delta_original','delta_swapped']],fresh_effects=eff))
save(out/'PARITY_PASS.json',dict(plain_hook_exact=True,historical_cache_equivalent=False,historical_comparisons=history))
slotdir=out/('slot_smoke' if a.smoke else 'slots');slotdir.mkdir(exist_ok=True)
selected=spec['slot_ids'][:2] if a.smoke else spec['slot_ids']
for i,sid in enumerate(selected):
    target=slotdir/(sid+'.json')
    if target.exists():
        assert json.loads(target.read_text())['plan_sha256']==sha(P/'plans'/(a.model+'.json'))
        continue
    r=records[sid];image=load_image(str(ROOT/r['image_path']));res={}
    for key in ['positive_caption','stress_caption']:
        text=plan['template'].format(caption_A=r[key],caption_B=r[key]);lg=forward(image,text)
        margin=float(lg[aid]-lg[bid]);prob=float(1/(1+np.exp(-np.clip(margin,-700,700))));top=tokenizer.decode([int(np.argmax(lg))]).strip()
        res[key]=dict(margin=margin,pA_conditional=prob,greedy_first_token=top,first_token_is_AB=top in ['A','B'],prompt_sha256=hashlib.sha256(text.encode()).hexdigest())
    eff,vec,lgs=diagnostic(image,prompts(r))
    margins=[float(l[aid]-l[bid]) for l in lgs[:2]]
    save(target,dict(subset_id=sid,image_id=r['image_id'],measurements=res,plan_sha256=sha(P/'plans'/(a.model+'.json')),fresh_effects=eff,fresh_order_gap=eff[1]-eff[0],fresh_margins=margins,fresh_strict=margins[0]>0 and margins[1]<0))
    if i%25==0:print('SLOTS',a.model,i+1,len(selected),flush=True)
if not a.smoke:
    items=[json.loads((slotdir/(sid+'.json')).read_text()) for sid in selected];summary=[]
    for cohort in ['all','e4_strict','fresh_strict']:
        group=[r for r in items if cohort=='all' or (cohort=='e4_strict' and int(old[r['subset_id']]['e4_any_error'])==0) or (cohort=='fresh_strict' and r['fresh_strict'])]
        for key in ['positive_caption','stress_caption']:
            rows=[dict(cluster_id=old[r['subset_id']]['cluster_id'],pA=r['measurements'][key]['pA_conditional'],invalid=float(not r['measurements'][key]['first_token_is_AB'])) for r in group]
            mean,ci,n=summarize_means(rows,['pA','invalid'])
            summary.append(dict(cohort=cohort,caption=key,n_items=len(rows),mean_pA=float(mean[0]),pA_ci=ci[:,0].tolist(),non_AB_first_token_rate=float(mean[1]),non_AB_ci=ci[:,1].tolist(),n_images=n,
                association=correlation([r['pA'] for r in rows],[r['fresh_order_gap'] for r in group],[r['cluster_id'] for r in rows]),historical_cache_association=correlation([r['pA'] for r in rows],[float(old[r['subset_id']]['order_gap']) for r in group],[r['cluster_id'] for r in rows])))
    save(out/'slot_summary.json',summary)
if spec['benchmark']:
    modes=plan['runtime']['modes']
    def mode_call(mode,image,texts):
        if mode=='six_prompt_diagnostic':return diagnostic(image,texts)
        count={'single_forward':1,'two_order_forwards':2,'six_plain_forwards':6}[mode]
        return [forward(image,text) for text in texts[:count]]
    trials=[]
    ids=spec['benchmark_ids'][:2] if a.smoke else spec['benchmark_ids']
    # Each mode gets the same three warmups before measurement.
    warm=records[ids[0]];im=load_image(str(ROOT/warm['image_path']));texts=prompts(warm)
    for mode in modes:
        for _ in range(3):mode_call(mode,im,texts)
    torch.cuda.synchronize()
    repeats=1 if a.smoke else plan['runtime']['repeats']
    for rep in range(repeats):
        for ix,sid in enumerate(ids):
            r=records[sid];im=load_image(str(ROOT/r['image_path']));texts=prompts(r)
            # Rotate order to reduce systematic warm-cache/order effects.
            order=modes[(rep+ix)%4:]+modes[:(rep+ix)%4]
            for mode in order:
                gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
                baseline=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
                result=mode_call(mode,im,texts);torch.cuda.synchronize();elapsed=time.perf_counter()-start
                trials.append(dict(subset_id=sid,repeat=rep,mode=mode,seconds=elapsed,baseline_allocated_bytes=baseline,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),incremental_allocated_bytes=torch.cuda.max_memory_allocated()-baseline))
                del result
            print('RUNTIME',a.model,rep,ix+1,len(ids),flush=True)
    save(out/('runtime_smoke.json' if a.smoke else 'runtime_trials.json'),trials)
    if not a.smoke:
        summary={}
        for mode in modes:
            t=[r for r in trials if r['mode']==mode];seconds=np.array([r['seconds'] for r in t])
            summary[mode]=dict(n=len(t),mean_seconds=float(seconds.mean()),median_seconds=float(np.median(seconds)),p90_seconds=float(np.quantile(seconds,.9)),
                max_peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in t),max_peak_reserved_bytes=max(r['peak_reserved_bytes'] for r in t),max_incremental_allocated_bytes=max(r['incremental_allocated_bytes'] for r in t))
        summary['diagnostic_over_single_ratio']=summary['six_prompt_diagnostic']['mean_seconds']/summary['single_forward']['mean_seconds']
        summary['diagnostic_over_six_plain_ratio']=summary['six_prompt_diagnostic']['mean_seconds']/summary['six_plain_forwards']['mean_seconds']
        save(out/'runtime_summary.json',summary)
    # Fresh extraction for offline direction fitting is timed separately, at one fixed layer.
    ids=spec['offline_ids'][:2] if a.smoke else spec['offline_ids'];v=[];metadata=[];torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
    for sid in ids:
        r=records[sid];im=load_image(str(ROOT/r['image_path']));_,vectors,_=diagnostic(im,prompts(r),[spec['layer']])
        for name,x in zip(['structured_stress_original','structured_stress_swapped','preserve_original','preserve_swapped','lexical_original','lexical_swapped'],vectors):
            metadata.append(dict(subset_id=sid,condition_name=name,layer_id=spec['layer'],vector_index=len(v)));v.append(x[0])
        if len(v)%150==0:print('OFFLINE_EXTRACTION',a.model,len(v)//6,len(ids),flush=True)
    torch.cuda.synchronize();seconds=time.perf_counter()-start
    prefix='offline_smoke' if a.smoke else 'offline';np.save(out/(prefix+'.npy'),np.stack(v));save(out/(prefix+'_metadata.json'),metadata)
    save(out/(prefix+'_extraction.json'),dict(items=len(ids),seconds=seconds,peak_allocated_bytes=torch.cuda.max_memory_allocated(),layer=spec['layer'],includes_image_loading=True))
    subprocess.run([sys.executable,str(P/'offline_fit.py'),str(out),prefix,str(spec['layer'])],check=True)
save(out/('SMOKE_PASS.json' if a.smoke else 'COMPLETE.json'),dict(passed=True,items=len(selected),benchmark=spec['benchmark']))
