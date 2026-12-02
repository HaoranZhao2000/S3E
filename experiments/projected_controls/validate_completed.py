"""Independent read-only audit of full E9/E10 records and saved actual state deltas."""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('legacy',type=Path);a=p.parse_args()
root=a.root; protocol=json.loads((root/'protocol.json').read_text()); done=json.loads((root/'COMPLETE.json').read_text())
assert done['prompts']==1000 and not done['smoke']
seen=set(); images=set(); nrows=0; graderr=0.; movementerr=0.; normerr=0.; zeroerr=0.; legacyerr=0.; comparisons=0
names=['stress_raw','stress_orth','preserve_raw','lexical_raw']+[f'random{i}_raw' for i in range(3)]+['preserve_orth','lexical_orth']+[f'random{i}_orth' for i in range(3)]+['local_readout']
expected={(n,x) for n in names for x in [0,.25,.5,.75,1]}
old={}
# Audit unchanged stress/preserve/lexical controls against every historical prompt.
mapnames={'stress_orth':'stress_orthogonal_local_readout','preserve_raw':'preserve_pc1_energy_matched','lexical_raw':'lexical_pc1_energy_matched'}
with (a.legacy/'intervention_raw.jsonl').open() as f:
 for line in f:
  r=json.loads(line)
  if float(r['alpha'])==1 and r['direction_type'] in mapnames.values():old[(str(r['subset_id']),r['condition_name'],r['direction_type'])]=r
for f in sorted((root/'prompts').glob('*.json')):
 obj=json.loads(f.read_text());sid=str(obj['subset_id']);order=obj['order'];key=(sid,order)
 assert key not in seen;seen.add(key);images.add(str(obj['image_id']))
 assert {(r['direction'],r['alpha']) for r in obj['results']}==expected and len(obj['results'])==65
 with np.load(f.with_suffix('.npz')) as z:
  g=z['gradient'].astype(np.float64);h=z['baseline_state'].astype(np.float64);d=z['actual_deltas'].astype(np.float64)
  assert d.shape==(65,len(h)) and g.shape==h.shape and np.isfinite(d).all() and np.isfinite(g).all()
  pred=np.einsum('ij,j->i',d,g)
  for i,r in enumerate(obj['results']):
   assert all(math.isfinite(r[x]) for x in ['margin_damage','first_order_prediction','nonlinear_residual','actual_movement_norm','norm_before','norm_after'])
   assert abs(r['margin_damage']-(r['baseline_margin']-r['intervened_margin']))<1e-10
   assert abs(r['nonlinear_residual']-(r['margin_damage']-r['first_order_prediction']))<1e-10
   graderr=max(graderr,abs(pred[i]-r['first_order_prediction']))
   movementerr=max(movementerr,abs(np.linalg.norm(d[i])-r['actual_movement_norm']))
   normerr=max(normerr,abs(np.linalg.norm(h-d[i])-r['norm_after']))
   if r['alpha']==0:
    assert np.count_nonzero(d[i])==0 and r['margin_damage']==r['first_order_prediction']==0
   if r['alpha']==1 and r['direction'] in mapnames:
    o=old[(sid,'structured_stress_'+order,mapnames[r['direction']])]
    legacyerr=max(legacyerr,abs(r['baseline_margin']-o['baseline_expected_margin']),abs(r['intervened_margin']-o['intervened_expected_margin']))
    comparisons+=1
 nrows+=len(obj['results'])
assert seen=={(s,o) for s in protocol['evaluation_ids'] for o in ['original','swapped']}
assert len(seen)==1000 and nrows==65000 and comparisons==3000
assert graderr<1e-8 and movementerr<.002 and normerr<.002
assert legacyerr<=.25
with np.load(root/'directions.npz') as z:
 orthdots={n:max(abs(float(z[n]@z['readout_'+o])) for o in ['original','swapped']) for n in names if n.endswith('_orth')}
 assert max(orthdots.values())<1e-5
hashes={}
repo_root=next(Path(x).parent.parent for x in protocol['inputs'] if x.endswith('/scripts/run_s3e_e5_layer_direction_intervention.py'))
for path,expected_hash in protocol['inputs'].items():
 input_path=Path(path) if Path(path).is_absolute() else repo_root/path
 digest=hashlib.sha256(input_path.read_bytes()).hexdigest();assert digest==expected_hash,path;hashes[path]=digest
out=dict(status='PASS',prompts=len(seen),items=len(protocol['evaluation_ids']),images=len(images),rows=nrows,
 max_gradient_dot_error=graderr,max_movement_norm_error=movementerr,max_after_norm_error=normerr,
 historical_comparisons=comparisons,max_historical_margin_difference=legacyerr,orthogonality_max_dot=orthdots,input_hashes_verified=len(hashes))
(root/'completion_validation.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
