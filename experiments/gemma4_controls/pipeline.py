#!/usr/bin/env python3
import argparse,json,subprocess,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
P=ROOT/'outputs/followup/gemma4_controls'
p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');a=p.parse_args()
def run(*args):
    print('RUN',*args,flush=True);subprocess.run([sys.executable,*map(str,args)],cwd=P,check=True)
if a.smoke:
    for case in ['aligned_smoke','blank','shuffle43']:
        run(Path(__file__).with_name('run_case.py'),case,'--smoke');run(Path(__file__).with_name('validate.py'),case,'--smoke')
    (P/'SMOKE_PASS.json').write_text(json.dumps(dict(passed=True,cases=['aligned_smoke','blank','shuffle43']),indent=2)+'\n')
else:
    start=time.time()
    try:
        assert json.loads((P/'SMOKE_PASS.json').read_text())['passed']
        for case in json.loads((P/'manifest.json').read_text())['cases']:
            run(Path(__file__).with_name('run_case.py'),case);run(Path(__file__).with_name('validate.py'),case)
        run(Path(__file__).with_name('summarize.py'))
        (P/'exit_status.json').write_text(json.dumps(dict(exit_code=0,finished_at=time.time(),elapsed_seconds=time.time()-start),indent=2)+'\n')
    except BaseException as e:
        (P/'exit_status.json').write_text(json.dumps(dict(exit_code=1,error=repr(e),finished_at=time.time()),indent=2)+'\n')
        traceback.print_exc();raise
