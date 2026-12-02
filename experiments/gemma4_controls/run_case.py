#!/usr/bin/env python3
"""Reuse the audited E14 extractor unchanged, with a separate case directory."""
import argparse,hashlib,importlib.util,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
P=ROOT/'outputs/followup/gemma4_controls'
p=argparse.ArgumentParser();p.add_argument('case');p.add_argument('--smoke',action='store_true');a=p.parse_args()
manifest=json.loads((P/'manifest.json').read_text());base=Path(manifest['base'])
assert hashlib.sha256((ROOT/'experiments/gemma4_12b/run.py').read_bytes()).hexdigest()==manifest['base_runner_sha256']
spec=importlib.util.spec_from_file_location('audited_e14',ROOT/'experiments/gemma4_12b/run.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.PKG=P/a.case
plan=json.loads((m.PKG/'plan.json').read_text())
for ds,s in plan['datasets'].items():
    assert hashlib.sha256(Path(s['path']).read_bytes()).hexdigest()==s['sha256']
if not a.smoke and (m.PKG/'COMPLETE.json').exists():
    print('Already complete:',a.case,flush=True)
elif a.smoke and (m.PKG/'SMOKE_PASS.json').exists():
    print('Smoke already complete:',a.case,flush=True)
else:m.run(plan,a.smoke)
