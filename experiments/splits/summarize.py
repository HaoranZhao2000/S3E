#!/usr/bin/env python3
"""E9/E10 summaries: alpha/direction/order-specific; paired image bootstrap."""
import argparse, csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, pearsonr


def write_csv(path, rows):
    if not rows:return
    with open(path,'w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def bootstrap(values, images, iterations=5000):
    values=np.asarray(values,float); images=np.asarray(images,str)
    unique,idx=np.unique(images,return_inverse=True)
    totals=np.bincount(idx,weights=values); counts=np.bincount(idx)
    rng=np.random.default_rng(20261025); means=[]
    for _ in range(iterations//250):
        sampled=rng.integers(0,len(unique),(250,len(unique)))
        means.extend((totals[sampled].sum(1)/counts[sampled].sum(1)).tolist())
    lo,hi=np.quantile(means,[.025,.975])
    return dict(mean=float(values.mean()),ci_low=float(lo),ci_high=float(hi),items=len(values),images=len(unique))


def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('output',type=Path);p.add_argument('--allow-partial',action='store_true');a=p.parse_args()
    complete=(a.input/'COMPLETE.json').exists()
    if not complete and not a.allow_partial:raise ValueError('Run is incomplete; use --allow-partial for explicitly interim summaries')
    a.output.mkdir(parents=True,exist_ok=True)
    records={};groups=defaultdict(list);prediction_groups=defaultdict(list)
    for path in sorted((a.input/'prompts').glob('*.json')):
        obj=json.loads(path.read_text())
        for r in obj['results']:
            k=(str(obj['subset_id']),obj['order'],r['direction'],r['alpha'])
            assert k not in records
            records[k]={**r,'image_id':str(obj['image_id'])}
    # Combine matched random directions first, then combine orders per item.
    for sid,order,direction,alpha in list(records):
        if direction!='random0_raw':continue
        for family in ['raw','orth']:
            src=[records[(sid,order,f'random{i}_{family}',alpha)] for i in range(3)]
            combined={k:float(np.mean([r[k] for r in src])) for k in ['margin_damage','first_order_prediction','nonlinear_residual','actual_movement_norm']}
            records[(sid,order,'random_mean_'+family,alpha)]={**combined,'image_id':src[0]['image_id']}
    for sid,order,direction,alpha in list(records):
        if order!='original':continue
        other=(sid,'swapped',direction,alpha)
        if other not in records:continue
        left=records[(sid,order,direction,alpha)];right=records[other]
        combined={k:(left[k]+right[k])/2 for k in ['margin_damage','first_order_prediction','nonlinear_residual','actual_movement_norm']}
        records[(sid,'balanced',direction,alpha)]={**combined,'image_id':left['image_id']}
    for (sid,order,direction,alpha),r in records.items():
        groups[(order,direction,alpha)].append((sid,r))
    effects=[]; predictions=[]
    for (order,direction,alpha),rows in sorted(groups.items()):
        vals=[r['margin_damage'] for _,r in rows];imgs=[r['image_id'] for _,r in rows]
        effects.append(dict(order=order,direction=direction,alpha=alpha,**bootstrap(vals,imgs)))
        if alpha==0:continue # zero-dose agreement is tautological, excluded from E10.
        actual=np.array(vals);pred=np.array([r['first_order_prediction'] for _,r in rows]);residual=actual-pred
        valid=len(actual)>2 and actual.std()>0 and pred.std()>0
        predictions.append(dict(order=order,direction=direction,alpha=alpha,n=len(actual),
            pearson=float(pearsonr(actual,pred).statistic) if valid else None,
            spearman=float(spearmanr(actual,pred).statistic) if valid else None,
            mae=float(np.abs(residual).mean()),rmse=float(np.sqrt(np.mean(residual**2))),
            zero_predictor_rmse=float(np.sqrt(np.mean(actual**2))),
            mean_actual=float(actual.mean()),mean_predicted=float(pred.mean()),
            residual_mean=float(residual.mean()),residual_ci_low=bootstrap(residual,imgs)['ci_low'],
            residual_ci_high=bootstrap(residual,imgs)['ci_high']))
    contrasts=[]
    for (order,direction,alpha),rows in sorted(groups.items()):
        if direction!='stress_orth':continue
        for control in ['preserve_raw','lexical_raw','random_mean_raw','preserve_orth','lexical_orth','random_mean_orth']:
            vals=[r['margin_damage']-records[(sid,order,control,alpha)]['margin_damage'] for sid,r in rows]
            contrasts.append(dict(order=order,alpha=alpha,contrast='stress_orth-minus-'+control,
                **bootstrap(vals,[r['image_id'] for _,r in rows])))
    write_csv(a.output/'E9_effects.csv',effects);write_csv(a.output/'E9_paired_contrasts.csv',contrasts);write_csv(a.output/'E10_prediction.csv',predictions)
    (a.output/'status.json').write_text(json.dumps(dict(complete=complete,interim=not complete,prompts=len(list((a.input/'prompts').glob('*.json'))),
        note='Pointwise 95% image-cluster CIs; no multiplicity correction. Random directions averaged within items. Balanced rows require both orders. E10 stratified by dose and direction; no fitted predictor.'),indent=2))

if __name__=='__main__':main()
