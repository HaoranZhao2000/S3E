#!/usr/bin/env python3
"""Prespecified CPU follow-up: perturbation prediction, option preference, subgroups."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 20261025
B = 2000
CONDITIONS = [f'{c}_{o}' for c in ('structured_stress','preserve','lexical') for o in ('original','swapped')]


def read_csv(path):
    return list(csv.DictReader(Path(path).open()))


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def image_id(value):
    return 'sugarcrepe_'+Path(str(value)).stem


def scan_logits(path):
    """Validate repeats and retain all six prompt margins, IDs, and prompt hashes."""
    records = {}
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for line in f:
            digest.update(line)
            r = json.loads(line)
            condition = r['condition_name']
            if condition not in CONDITIONS:
                continue
            margin = float(r['logit_A'])-float(r['logit_B'])
            assert np.isfinite(margin)
            assert abs(margin-float(r['A_minus_B_margin'])) < 1e-10
            value = (margin, image_id(r['image_id']), r['prompt_hash'])
            conditions = records.setdefault(r['subset_id'], {})
            if condition in conditions:
                assert conditions[condition] == value, 'Inconsistent repeated logits or prompt'
            conditions[condition] = value
    for conditions in records.values():
        assert set(conditions) == set(CONDITIONS)
        assert len({v[1] for v in conditions.values()}) == 1
    return records, digest.hexdigest()


def weighted_corr(x, y, w):
    total = w.sum()
    if total <= 0:
        return None
    xx = x - np.dot(w,x)/total
    yy = y - np.dot(w,y)/total
    denom = np.sqrt(np.dot(w,xx*xx)*np.dot(w,yy*yy))
    if denom <= 1e-20:
        return None
    return float(np.clip(np.dot(w,xx*yy)/denom,-1,1))


def rank_groups(x):
    return np.unique(np.asarray(x),return_inverse=True)[1]


def weighted_ranks(groups, w):
    counts = np.bincount(groups, weights=w)
    return (np.cumsum(counts)-.5*counts)[groups]


def weighted_spearman(gx, gy, w):
    return weighted_corr(weighted_ranks(gx,w),weighted_ranks(gy,w),w)


def ci(values):
    if not values:
        return None,None
    low, high = np.quantile(values,[.025,.975])
    return float(low),float(high)


def source_weights(inverse, n_clusters, rng):
    return rng.multinomial(n_clusters,np.full(n_clusters,1/n_clusters))[inverse].astype(float)


def correlation(x,y,clusters,iterations=B):
    x,y = np.asarray(x,float),np.asarray(y,float)
    _,inverse = np.unique(clusters,return_inverse=True)
    n = int(inverse.max())+1
    gx,gy=rank_groups(x),rank_groups(y)
    estimate=weighted_spearman(gx,gy,np.ones(len(x)))
    rng=np.random.default_rng(SEED)
    boot=[]
    for _ in range(iterations):
        value=weighted_spearman(gx,gy,source_weights(inverse,n,rng))
        if value is not None: boot.append(value)
    low,high=ci(boot)
    return dict(n_items=len(x),n_clusters=n,spearman=estimate,ci_low=low,ci_high=high,valid_bootstrap=len(boot))


def summarize_means(rows, fields, iterations=B):
    values=np.array([[float(r[f]) for f in fields] for r in rows])
    _,inverse=np.unique([r['cluster_id'] for r in rows],return_inverse=True)
    n=int(inverse.max())+1
    rng=np.random.default_rng(SEED)
    boot=[]
    for _ in range(iterations):
        w=source_weights(inverse,n,rng)
        boot.append(w@values/w.sum())
    bounds=np.quantile(boot,[.025,.975],axis=0)
    return values.mean(axis=0),bounds,n


def make_perturbation_rows(aligned, base_logits, control_logits):
    rows=[]
    for sid, conditions in sorted(control_logits.items()):
        source=aligned[sid]
        if source['e4_any_error']:
            continue
        for c in CONDITIONS:
            assert base_logits[sid][c][2] == conditions[c][2], 'Changed text in image control'
        mo=conditions['structured_stress_original'][0]
        ms=conditions['structured_stress_swapped'][0]
        row={k:source[k] for k in ('subset_id','cluster_id','split','stress_type','delta_balanced','confidence_min_abs_margin','confidence_mean_abs_margin')}
        row.update(target_id=conditions['structured_stress_original'][1],
                   error=int(not (mo>0 and ms<0)),tie=int(mo==0 or ms==0))
        rows.append(row)
    return rows


def fit_predictors(rows, outcome='error'):
    features={'stress_only':['delta_balanced'],
              'confidence_only':['confidence_min_abs_margin','confidence_mean_abs_margin'],
              'combined':['confidence_min_abs_margin','confidence_mean_abs_margin','delta_balanced']}
    train=np.array([r['split']=='train' for r in rows])
    test=~train
    y=np.array([r[outcome] for r in rows],int)
    if len(np.unique(y[train]))<2 or len(np.unique(y[test]))<2:
        return None,dict(reason='Single-class fixed train or test split; no split search',n_train=int(train.sum()),n_test=int(test.sum()))
    outputs={}
    fits=[]
    for name,keys in features.items():
        x=np.array([[r[k] for k in keys] for r in rows],float)
        clf=make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=2000,random_state=SEED))
        clf.fit(x[train],y[train])
        lr=clf.named_steps['logisticregression']
        assert max(lr.n_iter_)<2000
        outputs[name]=clf.predict_proba(x[test])[:,1]
        fits.append(dict(predictor=name,features=keys,coefficients=lr.coef_[0].tolist(),intercept=float(lr.intercept_[0]),
                         training_mean=clf.named_steps['standardscaler'].mean_.tolist(),training_scale=clf.named_steps['standardscaler'].scale_.tolist()))
    return dict(scores=outputs,y=y[test],test_rows=[r for r in rows if r['split']=='test'],fits=fits),dict(
        n_train=int(train.sum()),n_test=int(test.sum()),train_errors=int(y[train].sum()),test_errors=int(y[test].sum()),
        train_successes=int((1-y[train]).sum()),test_successes=int((1-y[test]).sum()),test_prevalence=float(y[test].mean()),
        n_train_source_images=len({r['cluster_id'] for r in rows if r['split']=='train'}),
        n_test_source_images=len({r['cluster_id'] for r in rows if r['split']=='test'}))


def metrics(y, score, weights):
    return np.array([roc_auc_score(y,score,sample_weight=weights),
                     average_precision_score(y,score,sample_weight=weights),
                     average_precision_score(1-y,1-score,sample_weight=weights)])


def evaluate_perturbation(rows, condition, split_mode, iterations=B):
    rows=sorted(rows,key=lambda r:r['subset_id'])
    test_sources={r['cluster_id'] for r in rows if r['split']=='test'}
    train_sources={r['cluster_id'] for r in rows if r['split']=='train'}
    assert not test_sources&train_sources
    if split_mode=='endpoint_disjoint_sensitivity':
        test_endpoints={r[k] for r in rows if r['split']=='test' for k in ('cluster_id','target_id')}
        rows=[r for r in rows if r['split']=='test' or (r['cluster_id'] not in test_endpoints and r['target_id'] not in test_endpoints)]
        train_endpoints={r[k] for r in rows if r['split']=='train' for k in ('cluster_id','target_id')}
        assert not train_endpoints&test_endpoints
    fitted,info=fit_predictors(rows)
    info.update(condition=condition,split_mode=split_mode)
    if fitted is None:
        return [],[],[],info
    test=fitted['test_rows']; y=fitted['y']; scores=fitted['scores']
    source_values,si=np.unique([r['cluster_id'] for r in test],return_inverse=True)
    target_values,ti=np.unique([r['target_id'] for r in test],return_inverse=True)
    target_overlap={r['target_id'] for r in rows if r['split']=='train'} & set(target_values)
    info['train_test_shared_targets']=len(target_overlap)
    summaries=[]
    schemes=['source_cluster'] + (['source_target_product_sensitivity'] if condition=='shuffled' else [])
    for scheme in schemes:
        boot={k:[] for k in scores}; diffs=[]
        rng=np.random.default_rng(SEED)
        for _ in range(iterations):
            w=source_weights(si,len(source_values),rng)
            if scheme=='source_target_product_sensitivity':
                w*=source_weights(ti,len(target_values),rng)
            if w[y==0].sum()==0 or w[y==1].sum()==0:
                continue
            current={name:metrics(y,score,w) for name,score in scores.items()}
            for name,value in current.items(): boot[name].append(value)
            diffs.append(current['combined']-current['confidence_only'])
        point={name:metrics(y,score,np.ones(len(y))) for name,score in scores.items()}
        point['combined_minus_confidence']=point['combined']-point['confidence_only']
        boot['combined_minus_confidence']=diffs
        for name,values in point.items():
            bounds=np.quantile(boot[name],[.025,.975],axis=0) if boot[name] else np.full((2,3),np.nan)
            result=dict(info,predictor=name,bootstrap_scheme=scheme,valid_bootstrap=len(boot[name]))
            for j,key in enumerate(('auc','ap_error','ap_success')):
                result[key]=float(values[j]); result[key+'_ci_low']=float(bounds[0,j]);result[key+'_ci_high']=float(bounds[1,j])
            summaries.append(result)
    predictions=[dict(subset_id=r['subset_id'],source_image=r['cluster_id'],target_image=r['target_id'],
                      condition=condition,split_mode=split_mode,label=int(yy),predictor=name,probability=float(pp))
                 for name,score in scores.items() for r,yy,pp in zip(test,y,score)]
    fits=[dict(condition=condition,split_mode=split_mode,**r) for r in fitted['fits']]
    return summaries,predictions,fits,info


def preference_analysis(rows, logits):
    extended=[]
    for r in rows:
        r=dict(r)
        for control in ('preserve','lexical'):
            mo=logits[r['subset_id']][control+'_original'][0]
            ms=logits[r['subset_id']][control+'_swapped'][0]
            for order,margin in [('original',mo),('swapped',ms)]:
                r[f'{control}_pA_{order}']=float(expit(margin))
            r[control+'_mean_pA']=float((expit(mo)+expit(ms))/2)
            r[control+'_mean_margin']=(mo+ms)/2
        extended.append(r)
    correlations=[];means=[]
    for cohort,subset in [('all',extended),('e1_strict',[r for r in extended if r['e1_any_error']==0]),
                          ('e4_strict_sensitivity',[r for r in extended if r['e4_any_error']==0])]:
        fields=[f'{c}_pA_{o}' for c in ('preserve','lexical') for o in ('original','swapped')]
        values,bounds,n=summarize_means(subset,fields)
        for j,field in enumerate(fields):
            means.append(dict(cohort=cohort,field=field,n_items=len(subset),n_images=n,mean=float(values[j]),ci_low=float(bounds[0,j]),ci_high=float(bounds[1,j])))
        for control in ('preserve','lexical'):
            for feature in ('mean_pA','mean_margin'):
                field=control+'_'+feature
                stats=correlation([r[field] for r in subset],[r['order_gap'] for r in subset],[r['cluster_id'] for r in subset])
                correlations.append(dict(cohort=cohort,control=control,feature=feature,outcome='delta_swapped_minus_original',**stats))
    return extended,means,correlations


def subgroup_analysis(rows):
    correlations=[];summaries=[];differences=[]
    scopes=[('all',rows)]+[(t,[r for r in rows if r['stress_type']==t]) for t in sorted({r['stress_type'] for r in rows})]
    for kind,subset in scopes:
        for behavior in ('strict_correct','one_side_correct','both_wrong'):
            group=[r for r in subset if r['behavior_group']==behavior]
            if not group: continue
            fields=['delta_original','delta_swapped','delta_balanced']
            m,b,n=summarize_means(group,fields)
            for j,field in enumerate(fields):
                summaries.append(dict(stress_type=kind,behavior=behavior,field=field,n_items=len(group),n_images=n,
                                      mean=float(m[j]),ci_low=float(b[0,j]),ci_high=float(b[1,j])))
        for cohort in ('e1_strict','e4_strict_sensitivity'):
            group=[r for r in subset if r['e1_any_error' if cohort=='e1_strict' else 'e4_any_error']==0]
            for order in ('original','swapped','balanced'):
                stats=correlation([r['delta_'+order] for r in group],[r['correct_margin_'+order] for r in group],[r['cluster_id'] for r in group])
                correlations.append(dict(stress_type=kind,cohort=cohort,order=order,**stats))
        clusters,inv=np.unique([r['cluster_id'] for r in subset],return_inverse=True)
        rng=np.random.default_rng(SEED)
        x=np.array([r['delta_balanced'] for r in subset])
        masks={g:np.array([r['behavior_group']==g for r in subset]) for g in ('strict_correct','one_side_correct','both_wrong')}
        for behavior in ('one_side_correct','both_wrong'):
            left,right=masks[behavior],masks['strict_correct']
            boot=[]
            if not left.any() or not right.any():continue
            for _ in range(B):
                w=source_weights(inv,len(clusters),rng)
                if w[left].sum() and w[right].sum():
                    boot.append(float(np.dot(w[left],x[left])/w[left].sum()-np.dot(w[right],x[right])/w[right].sum()))
            low,high=ci(boot)
            differences.append(dict(stress_type=kind,contrast=behavior+'_minus_strict_correct',n_left=int(left.sum()),n_right=int(right.sum()),
                                    difference=float(x[left].mean()-x[right].mean()),ci_low=low,ci_high=high,valid_bootstrap=len(boot)))
    return correlations,summaries,differences


def load_aligned(path):
    rows=read_csv(path)
    for r in rows:
        for k in ('e1_any_error','e4_any_error'):r[k]=int(r[k])
        for k in ('delta_original','delta_swapped','delta_balanced','order_gap','margin_original','margin_swapped',
                  'confidence_min_abs_margin','confidence_mean_abs_margin'):r[k]=float(r[k])
        r['correct_margin_original']=r['margin_original']
        r['correct_margin_swapped']=-r['margin_swapped']
        r['correct_margin_balanced']=(r['margin_original']-r['margin_swapped'])/2
    return rows


def run(root, model):
    model_dir = root / 'outputs/paper/sugarcrepe/models' / model
    item_path = root / 'outputs/followup/item_scores' / model / 'item_scores.csv'
    rows=load_aligned(item_path);aligned={r['subset_id']:r for r in rows}
    output=root/'outputs/followup/behavior'/model
    output.mkdir(parents=True,exist_ok=False)
    print('Scan aligned logits:',model,flush=True)
    logits,sha=scan_logits(model_dir/'e4_layer_direction_structure'/'decision_state_metadata.jsonl')
    assert set(aligned)==set(logits)
    for sid,r in aligned.items():
        assert r['cluster_id']==logits[sid]['structured_stress_original'][1]
        assert r['margin_original']==logits[sid]['structured_stress_original'][0]
        assert r['margin_swapped']==logits[sid]['structured_stress_swapped'][0]
    sources=[dict(role='aligned',metadata_sha256=sha)]
    prediction=[];predictions=[];fits=[];cohorts=[];perturb_rows=[]
    if model in ('qwen3vl_8b','internvl3_8b'):
        ext=root/'outputs/paper/extensions/sugarcrepe'/model
        for condition in ('blank','shuffled'):
            control,sha=scan_logits(ext/(condition+'_image')/'e4_layer_direction_structure/decision_state_metadata.jsonl')
            assert len(control)==1000
            sources.append(dict(role=condition,metadata_sha256=sha))
            part=make_perturbation_rows(aligned,logits,control)
            if condition=='shuffled':assert all(r['cluster_id']!=r['target_id'] for r in part)
            perturb_rows.extend(dict(condition=condition,**r) for r in part)
            for split_mode in ['source_disjoint']+(['endpoint_disjoint_sensitivity'] if condition=='shuffled' else []):
                print('E6:',model,condition,split_mode,flush=True)
                summary,pred,fit,info=evaluate_perturbation(part,condition,split_mode)
                prediction.extend(summary);predictions.extend(pred);fits.extend(fit);cohorts.append(info)
        write_csv(output/'E6_prediction_summary.csv',prediction)
        write_csv(output/'E6_heldout_predictions.csv',predictions)
        write_csv(output/'E6_eligible_items.csv',perturb_rows)
        dump(output/'E6_fits.json',fits);dump(output/'E6_cohorts.json',cohorts)
    print('E7 option preference:',model,flush=True)
    extended,means,corr=preference_analysis(rows,logits)
    write_csv(output/'E7_item_scores.csv',extended)
    write_csv(output/'E7_option_preference_means.csv',means)
    write_csv(output/'E7_order_correlations.csv',corr)
    print('E8 subgroups:',model,flush=True)
    corr,means,diffs=subgroup_analysis(rows)
    write_csv(output/'E8_margin_correlations.csv',corr)
    write_csv(output/'E8_group_summaries.csv',means)
    write_csv(output/'E8_group_differences.csv',diffs)
    dump(output/'audit.json',dict(status='COMPLETE',model=model,sources=sources,seed=SEED,bootstrap_iterations=B,
                                 aligned_items_sha256=hashlib.sha256(item_path.read_bytes()).hexdigest(),
                                 script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                 probability_definition='P(A | A or B)=sigmoid(logit_A-logit_B); not unconditional token probability',
                                 prediction_features='Only aligned stress and unsigned aligned confidence; no perturbed logits in features',
                                 caveats=['One fixed shuffle, preselected E1-strict cohort, then aligned E4-strict eligibility',
                                          'Error means disagreement with the original image label after evidence removal/replacement; not independently labeled correctness for the replacement image',
                                          'Source-target product bootstrap is a two-way dependency sensitivity, conditional on fitted model and fixed permutation',
                                          'Exploratory multiple comparisons; no multiplicity correction']))
    print('COMPLETE',model,flush=True)


def selftest():
    x=np.array([1,1,2,4,4,7.]);y=np.array([2,1,1,3,6,6.]);w=np.array([2,0,3,1,2,1])
    observed=weighted_spearman(rank_groups(x),rank_groups(y),w)
    expected=float(spearmanr(np.repeat(x,w),np.repeat(y,w)).statistic)
    np.testing.assert_allclose(observed,expected,atol=1e-14)
    rows=[dict(subset_id=str(i),cluster_id=str(i//2),target_id=str((i+7)//2),split='test' if i//2%3==0 else 'train',
               delta_balanced=float(i%7),confidence_min_abs_margin=float(i%11),confidence_mean_abs_margin=float(i%13),error=int(i%4==0)) for i in range(120)]
    one,info=fit_predictors(rows)
    changed=[dict(r,error=1-r['error']) if r['split']=='test' else dict(r) for r in rows]
    two,_=fit_predictors(changed)
    assert one['fits']==two['fits']
    _,_,_,audit=evaluate_perturbation(rows,'shuffled','endpoint_disjoint_sensitivity',iterations=10)
    assert audit.get('train_test_shared_targets',0)==0
    base={'x':dict(subset_id='x',cluster_id='source',split='train',stress_type='t',delta_balanced=1.,confidence_min_abs_margin=2.,confidence_mean_abs_margin=3.,e4_any_error=0)}
    original={'x':{c:(2.,'source','hash'+c) for c in CONDITIONS}}
    control={'x':{c:(-2.,'target','hash'+c) for c in CONDITIONS}}
    data=make_perturbation_rows(base,original,control)
    assert data[0]['error']==1 and data[0]['delta_balanced']==1. and data[0]['target_id']=='target'
    base['x']['e4_any_error']=1
    assert make_perturbation_rows(base,original,control)==[]
    print('PASS: weighted tie ranks, held-out-label invariance, endpoint isolation, aligned-only features, eligibility')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    p.add_argument('--model')
    p.add_argument('--selftest',action='store_true')
    args=p.parse_args()
    if args.selftest:selftest()
    elif args.model:run(args.root.resolve(),args.model)
    else:p.error('--model is required for analysis')
