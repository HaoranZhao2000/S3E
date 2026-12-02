import json,resource,sys,time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from e5_order_direction_estimators import paired_residual_mean_aware_bundle
out=Path(sys.argv[1]);prefix=sys.argv[2];layer=int(sys.argv[3]);start=time.perf_counter()
vectors=np.load(out/(prefix+'.npy'));meta=json.loads((out/(prefix+'_metadata.json')).read_text());loadtime=time.perf_counter()-start
ids={r['subset_id'] for r in meta};timings=[]
for _ in range(3):
    start=time.perf_counter();directions,offsets,centers,audit=paired_residual_mean_aware_bundle(vectors,meta,ids,layer);timings.append(time.perf_counter()-start)
assert all(np.isfinite(v).all() for v in directions.values())
(out/(sys.argv[4] if len(sys.argv)>4 else prefix+'_fit.json')).write_text(json.dumps(dict(items=len(ids),layer=layer,load_seconds=loadtime,fit_seconds=timings,
    peak_process_rss_bytes=int(next(x.split()[1] for x in Path('/proc/self/status').read_text().splitlines() if x.startswith('VmHWM:')))*1024,raw_getrusage_maxrss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,memory_method='/proc/self/status VmHWM for current exec address space; raw getrusage may inherit pre-exec parent RSS',scope='CPU fixed-layer direction fitting incl lexical PCA; no layer search or readout-gradient fitting'),indent=2))
