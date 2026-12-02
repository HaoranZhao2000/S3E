#!/usr/bin/env python3
"""Paired image effects; source-cluster and endpoint-dependence sensitivity."""
import collections,hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
P=ROOT/'outputs/followup/gemma4_controls'
manifest=json.loads((P/'manifest.json').read_text());base=Path(manifest['base'])
orders=['original','swapped','balanced']

def bootstrap(groups,endpoint=False,resample_seeds=False):
    if not groups or any(not g for g in groups):
        return dict(mean=None,ci95=None,valid_bootstrap=0,reason='At least one seed has no matched items; no equal-five-seed estimate.')
    keys=['source_cluster','target_cluster'] if endpoint else ['source_cluster']
    universe=sorted({r[k] for g in groups for r in g for k in keys});ix={k:i for i,k in enumerate(universe)};n=len(ix)
    arrays=[]
    for g in groups:
        vals=np.array([r['differences'] for r in g]);src=np.array([ix[r['source_cluster']] for r in g]);tgt=np.array([ix[r['target_cluster']] for r in g]) if endpoint else None
        arrays.append((vals,src,tgt))
    rng=np.random.default_rng(20261026);draws=[]
    for b in range(5000):
        weights=rng.multinomial(n,np.full(n,1/n));estimates=[]
        seeds=rng.integers(0,len(groups),len(groups)) if resample_seeds else range(len(groups))
        for seed in seeds:
            vals,src,tgt=arrays[seed];w=weights[src].astype(float)
            if endpoint:w*=weights[tgt]
            if not w.sum():break
            estimates.append(w@vals/w.sum())
        if len(estimates)==len(groups):draws.append(np.mean(estimates,axis=0))
    return dict(mean=np.mean([v.mean(axis=0) for v,s,t in arrays],axis=0).tolist(),
                ci95=np.quantile(draws,[.025,.975],axis=0).tolist() if draws else None,
                valid_bootstrap=len(draws),bootstrap_requested=5000,n_clusters=len(universe),n_seeds=len(groups),order=orders)

def main():
    results=[];paired=[];seedgroups=collections.defaultdict(list)
    original={ds:{r['subset_id']:r for r in map(json.loads,(base/'item_results.jsonl').read_text().splitlines()) if r['source']==ds} for ds in ['winoground','sugarcrepe']}
    for case in manifest['cases']:
        folder=P/case;assert json.loads((folder/'AUDIT_COMPLETE.json').read_text())['passed']
        plan=json.loads((folder/'plan.json').read_text())
        for ds,spec in plan['datasets'].items():
            maps=Path(spec['mapping']);assert hashlib.sha256(maps.read_bytes()).hexdigest()==spec['mapping_sha256']
            mappings={r['subset_id']:r for r in json.loads(maps.read_text())}
            ctrl={r['subset_id']:r for r in map(json.loads,(folder/'item_results.jsonl').read_text().splitlines()) if r['source']==ds}
            aligned=original[ds];assert set(ctrl)==set(aligned)==set(mappings)
            cohort={sid for sid,r in aligned.items() if r['strict_correct']}
            retained={sid for sid in cohort if ctrl[sid]['strict_correct']}
            invalid=sum(any(ctrl[sid]['details']['structured_stress_'+o]['greedy_response'] not in ['A','B','A.','B.'] for o in ['original','swapped']) for sid in cohort)
            for role,ids in [('all_aligned_correct',cohort),('matched_original_answer',retained)]:
                rows=[]
                for sid in sorted(ids):
                    m=mappings[sid];assert str(aligned[sid]['cluster'])==m['source_cluster']
                    r={**m,'dataset':ds,'case':case,'cohort':role,
                       'differences':[aligned[sid]['effect_'+o]-ctrl[sid]['effect_'+o] for o in orders]}
                    rows.append(r);paired.append(r)
                for endpoint in ([False] if case=='blank' else [False,True]):
                    results.append(dict(dataset=ds,case=case,cohort=role,n_tested=len(ctrl),n_aligned_correct=len(cohort),
                        n_retained=len(retained),n_excluded=len(cohort-retained),n_invalid_control_items_in_aligned_cohort=invalid,
                        scheme='shared_source_target_cluster_sensitivity' if endpoint else 'source_cluster',
                        **bootstrap([rows],endpoint=endpoint)))
                if case.startswith('shuffle'):seedgroups[(ds,role)].append(rows)
    for (ds,role),groups in seedgroups.items():
        assert len(groups)==5
        for endpoint in [False,True]:
            results.append(dict(dataset=ds,case='equal_five_seed_mean',cohort=role,
                scheme='seed_plus_shared_endpoint_sensitivity' if endpoint else 'seed_plus_source_cluster',
                n_per_seed=[len(g) for g in groups],**bootstrap(groups,endpoint=endpoint,resample_seeds=True)))
    (P/'paired_items.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in paired))
    (P/'image_effects.json').write_text(json.dumps(results,indent=2)+'\n')
    (P/'COMPLETE.json').write_text(json.dumps(dict(status='COMPLETE',cases=6,items=10800,source_items=1800,caveats=manifest['caveats']),indent=2)+'\n')
    print(json.dumps(results,indent=2),flush=True)

if __name__=='__main__':main()
