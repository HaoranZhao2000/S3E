"""Image-control effects with retained/excluded counts and fixed-shuffle uncertainty."""
import argparse,csv,json,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
p=argparse.ArgumentParser();p.add_argument('plan',type=Path);a=p.parse_args();plan=json.loads(a.plan.read_text());root=Path(plan['root']);repo=Path(plan['repo']);out=a.plan.parent/'results'/(a.plan.stem+'_summary');out.mkdir(exist_ok=True)
sys.path.insert(0,str(root/'release_tools'))
from audit_image_control_matched_behavior import load_behavior_from_metadata

def scores(path):return {r['subset_id']:float(r['preserve_anchor_delta_paired_mean']) for r in csv.DictReader(open(path))}
def write(name,rows):
 if not rows:return
 with (out/name).open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def boot(groups,scheme,draw_seeds=False,B=5000):
 """Equal weight per nonempty seed. Shared source/image weights across replicates."""
 groups=[g for g in groups if g]
 if not groups:return dict(mean=None,ci_low=None,ci_high=None,valid_bootstrap=0,n_nonempty_seeds=0)
 keys=['source_image','target_image'] if scheme=='shared_image_endpoint_sensitivity' else ['source_image']
 universe=sorted({r[k] for g in groups for r in g for k in keys});lookup={v:i for i,v in enumerate(universe)};n=len(universe)
 arrays=[(np.array([r['difference'] for r in g]),np.array([lookup[r['source_image']] for r in g]),np.array([lookup[r['target_image']] for r in g]) if len(keys)==2 else None) for g in groups]
 rng=np.random.default_rng(20261025);samples=[]
 for _ in range(B):
  w=rng.multinomial(n,np.full(n,1/n));means=[]
  selected=rng.integers(0,len(groups),len(groups)) if draw_seeds else range(len(groups))
  for i in selected:
   vals,source,target=arrays[i];weight=w[source].astype(float)
   if scheme=='shared_image_endpoint_sensitivity':weight*=w[target]
   denom=weight.sum()
   if denom<=0:break
   means.append(float(weight@vals/denom))
  if len(means)==len(groups):samples.append(float(np.mean(means)))
 lo,hi=np.quantile(samples,[.025,.975]) if samples else (None,None)
 return dict(mean=float(np.mean([x[0].mean() for x in arrays])),ci_low=None if lo is None else float(lo),ci_high=None if hi is None else float(hi),valid_bootstrap=len(samples),n_nonempty_seeds=len(groups))

canonical={r['subset_id']:r for r in map(json.loads,(repo/'data/s3e/aaai_public/frozen_by_dataset/sugarcrepe/s3e_aaai_sugarcrepe_seed42.jsonl').open())}
if 'shuffles' in plan:
 jobs=plan['shuffles'];base_scores=scores(plan['aligned_scores']);base_behavior=load_behavior_from_metadata(Path(plan['aligned_metadata']),'aligned')
else:
 jobs=plan['controls'];base_scores=scores(Path(plan['aligned']['output'])/'scores/preserve_anchor_layer_mean_item_scores.csv');base_behavior=load_behavior_from_metadata(Path(plan['aligned']['output'])/'e4/decision_state_metadata.jsonl','aligned')
items=[];summary=[];grouped=defaultdict(list)
for job in jobs:
 cfg=__import__('yaml').safe_load(Path(job['config']).read_text());records={r['subset_id']:r for r in map(json.loads,Path(cfg['subset_path']).open())}
 control=scores(Path(job['output'])/'scores/preserve_anchor_layer_mean_item_scores.csv');behavior=load_behavior_from_metadata(Path(job['output'])/'e4/decision_state_metadata.jsonl',job['name'])
 assert set(control)==set(records) and len(control)==job['n']
 cohort=set(control)&base_behavior['strict_correct_ids'];retained=cohort&behavior['strict_correct_ids'];excluded=cohort-retained
 for role,selected in [('all_aligned_correct',cohort),('matched_original_answer',retained)]:
  rows=[]
  for sid in sorted(selected):
   x=dict(case=job['name'],cohort=role,subset_id=sid,source_image=str(canonical[sid]['image_id']),target_image=str(records[sid]['image_id']),aligned=base_scores[sid],control=control[sid],difference=base_scores[sid]-control[sid])
   rows.append(x);items.append(x)
  grouped[role].append(rows)
  schemes=['source_image'] if 'blank' in job['name'] else ['source_image','shared_image_endpoint_sensitivity']
  for scheme in schemes:
   summary.append(dict(case=job['name'],cohort=role,scheme=scheme,n_tested=len(control),n_aligned_correct=len(cohort),n_retained=len(retained),n_excluded=len(excluded),
    retained_aligned_mean=float(np.mean([base_scores[sid] for sid in retained])) if retained else None,
    excluded_aligned_mean=float(np.mean([base_scores[sid] for sid in excluded])) if excluded else None,**boot([rows],scheme)))
if 'shuffles' in plan:
 for role,groups in grouped.items():
  for scheme in ['source_image','shared_image_endpoint_sensitivity']:
   summary.append(dict(case='equal_seed_average',cohort=role,scheme='seed_resampling_plus_'+scheme,n_tested=sum(j['n'] for j in jobs),n_aligned_correct=None,n_retained=None,n_excluded=None,retained_aligned_mean=None,excluded_aligned_mean=None,**boot(groups,scheme,draw_seeds=True)))
write('image_effects.csv',summary);write('paired_items.csv',items)
if 'intervention_output' in plan:
 # Average repeated random directions within each source item/order before inference.
 cells=defaultdict(list)
 for row in map(json.loads,(Path(plan['intervention_output'])/'intervention_raw.jsonl').open()):
  order='original' if row['condition_name'].endswith('_original') else 'swapped'
  cells[(row['subset_id'],order,row['direction_type'],float(row['alpha']))].append(-float(row['delta_expected_margin']))
 vals={k:float(np.mean(v)) for k,v in cells.items()}
 for sid,order,direction,alpha in list(vals):
  if order=='original':vals[(sid,'balanced',direction,alpha)]=(vals[(sid,'original',direction,alpha)]+vals[(sid,'swapped',direction,alpha)])/2
 groups=defaultdict(list)
 for (sid,order,direction,alpha),damage in vals.items():groups[(order,direction,alpha)].append(dict(source_image=str(canonical[sid]['image_id']),target_image=str(canonical[sid]['image_id']),difference=damage))
 effects=[dict(order=o,direction=d,alpha=alpha,**boot([rows],'source_image')) for (o,d,alpha),rows in sorted(groups.items())]
 write('intervention_image_cluster_effects.csv',effects)
 contrasts=[]
 for o,d,alpha in sorted(groups):
  if d!='stress_pc1':continue
  for ctrl in ['preserve_pc1_energy_matched','lexical_pc1_energy_matched','random_energy_matched']:
   if (o,ctrl,alpha) not in groups:continue
   rows=[dict(source_image=str(canonical[s]['image_id']),target_image=str(canonical[s]['image_id']),difference=v-vals[(s,o,ctrl,alpha)]) for (s,order,di,al),v in vals.items() if (order,di,al)==(o,d,alpha)]
   contrasts.append(dict(order=o,alpha=alpha,control=ctrl,**boot([rows],'source_image')))
 write('intervention_image_cluster_contrasts.csv',contrasts)
(out/'COMPLETE.json').write_text(json.dumps(dict(status='COMPLETE',cases=len(jobs),bootstrap_iterations=5000,
 caveats=['Original-answer retention on replacement images is not independently annotated correctness.',
 'The shared-image endpoint bootstrap is a dependency sensitivity, not an exact finite-sample guarantee.',
 'Across-shuffle intervals resample only five fixed independent derangements; uncertainty estimates may be imprecise.',
 'Matched cohorts vary by shuffle and all retained/excluded counts are reported; no sign-based selection.',
 'Gemma, where applicable, uses a new 512-discovery/500-evaluation subset and unprojected paired-residual interventions with norm restoration.']),indent=2)+'\n')
print(json.dumps(summary,indent=2),flush=True)
