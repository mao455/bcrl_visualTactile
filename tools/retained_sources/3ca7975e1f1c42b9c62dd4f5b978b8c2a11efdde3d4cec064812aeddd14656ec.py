"""CPU-only two-lane estimator scheduling probe on existing training histories."""
import json,time,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import h5py,numpy as np,torch
from visuotactile.sensor_feedback import profile,OnlineGeometry
from visuotactile.training_resources import atomic_json
from visuotactile.compact import sha256
R=Path('outputs/visuotactile/run/ab_next_stage_20261203_01').resolve()
O=R/'frontend_sensor_thread_benchmark01';O.mkdir(exist_ok=False)
torch.set_num_threads(1);assert not torch.cuda.is_initialized()
config=profile(R/'sensor_geometry_cache_correction_v1')
data=json.loads((R/'correction_round01_recovery01/learning_cache_recovery01/A/state_data/data.json').read_text())
ids=data['splits']['train'][:2];session=json.loads((R/'session.json').read_text())
atomic_json(O/'registration.json',dict(utc=time.time(),identities=ids,frames_each=120,orders=['serial','parallel','parallel','serial'],threads=2,
    scope='CPU estimator only, prepared current RGB-D/FK inputs; excludes HDF5 conversion, policy/GPU/physics/render',new_physics=0,optimizer_updates=0,source_sha256=sha256(__file__),deadline=session['deadline']))
files=[h5py.File(data['entries'][i]['path']) for i in ids]
groups=[f['episodes'][data['entries'][i]['episode']] for f,i in zip(files,ids)]
metadata=[json.loads(f.attrs['metadata_json']) for f in files]
cached=[np.load(Path(config['cache_root'])/(i+'.npz'))['condition'][:120] for i in ids]
rows=[];began=time.time()
try:
 with ThreadPoolExecutor(max_workers=2) as pool:
  for trial,mode in enumerate(['serial','parallel','parallel','serial']):
   trackers=[OnlineGeometry(config,m) for m in metadata];outputs=[[],[]];seconds=[]
   for tick in range(120):
    if time.time()>session['deadline']:raise RuntimeError('Finite session expired')
    packets=[]
    for g in groups:
     packets.append(dict(image=np.concatenate([g['frames/rgb_u8'][tick].astype(np.float32)/255.,g['frames/depth_m'][tick]],axis=1),
         depth_valid=g['frames/depth_valid'][tick].astype(bool),proprio=g['obs/proprio'][tick],
         actuator_target_rad=g['obs/actuator_target_rad'][tick],episode_id=1,step_id=tick))
    start=time.perf_counter()
    if mode=='parallel':
     futures=[pool.submit(t.observe,**p) for t,p in zip(trackers,packets)];values=[f.result() for f in futures]
    else:values=[t.observe(**p) for t,p in zip(trackers,packets)]
    seconds.append(time.perf_counter()-start)
    for output,value in zip(outputs,values):output.append(value)
   assert all(np.array_equal(np.asarray(a),b) for a,b in zip(outputs,cached))
   row=dict(trial=trial,mode=mode,frames_per_lane=120,exact_against_cache=True,warmup_ticks=12,
       p50_s=float(np.quantile(seconds[12:],.5)),p95_s=float(np.quantile(seconds[12:],.95)),seconds=seconds)
   rows.append(row);atomic_json(O/'progress.json',dict(completed_trials=len(rows),utc=time.time()))
finally:
 for f in files:f.close()
assert not torch.cuda.is_initialized()
summary={m:{q:float(np.quantile([t for r in rows if r['mode']==m for t in r['seconds'][12:]],v)) for q,v in [('p50_s',.5),('p95_s',.95)]} for m in ['serial','parallel']}
atomic_json(O/'result.json',dict(passed=True,rows=rows,summary=summary,utc=time.time(),wall_s=time.time()-began,cuda_initialized=False,new_physics=0,
    limitation='Concurrent with two frontend training owners; CPU prepared-packet estimator timing only, no complete-loop speedup claim. No production scheduling change.'))
print(json.dumps(summary))
