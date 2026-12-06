"""Full real training histories, isolated per-lane CPU estimation in two threads."""
import json,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import h5py,numpy as np,torch
from tools.ab_next_stage import ROOT,read
from visuotactile.sensor_feedback import profile,OnlineGeometry
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
torch.set_num_threads(1);started=time.time()
out=ROOT/'repaired_sensor_thread_benchmark02';out.mkdir(exist_ok=False)
cfg=profile(ROOT/'sensor_geometry_reinitialize_r04_v1')
data=read(ROOT/'correction_round04_attempt01/learning_data_attempt02/A/state_data/data.json')
ids=['r04_A_291204100','r04_B_291204101'];assert all(i in data['splits']['train'] for i in ids)
geometry={r['identity']:r for r in read(Path(cfg['cache_root'])/'complete.json')['episodes']}
atomic_json(out/'registration.json',dict(utc=started,identities=ids,full_histories=True,orders=['serial','parallel','parallel','serial'],
 source_sha256=sha256(__file__),sensor=cfg,threads=2,formal_updates=0,new_physics=0,
 scope='Prepared current CPU RGB-D/FK packets; excludes transfer,HDF5,neural policy and physics; concurrent with two A/B learning owners'))
files=[h5py.File(data['entries'][i]['path']) for i in ids]
groups=[f['episodes'][data['entries'][i]['episode']] for f,i in zip(files,ids)]
metadata=[json.loads(f.attrs['metadata_json']) for f in files]
cached=[np.load(geometry[i]['cache'])['condition'].copy() for i in ids]
lengths=[len(x) for x in cached];rows=[];reference=None
def without_times(record):
 if isinstance(record,dict):return {k:without_times(v) for k,v in record.items() if k not in ('wall_s','fit_s')}
 if isinstance(record,list):return [without_times(v) for v in record]
 return record
try:
 with ThreadPoolExecutor(max_workers=2) as pool:
  for trial,mode in enumerate(['serial','parallel','parallel','serial']):
   trackers=[OnlineGeometry(cfg,m) for m in metadata];outputs=[[],[]];timings=[]
   for tick in range(max(lengths)):
    active=[i for i,n in enumerate(lengths) if tick<n];packets={}
    for lane in active:
     g=groups[lane];packets[lane]=dict(image=np.concatenate([g['frames/rgb_u8'][tick].astype(np.float32)/255.,g['frames/depth_m'][tick]],axis=1),
      depth_valid=g['frames/depth_valid'][tick].astype(bool),proprio=g['obs/proprio'][tick],
      actuator_target_rad=g['obs/actuator_target_rad'][tick],episode_id=1,step_id=tick)
    t=time.perf_counter()
    if mode=='parallel' and len(active)>1:
     futures=[pool.submit(trackers[i].observe,**packets[i]) for i in active];values=[v.result() for v in futures]
    else:values=[trackers[i].observe(**packets[i]) for i in active]
    timings.append(dict(tick=tick,active_lanes=len(active),seconds=time.perf_counter()-t))
    for lane,value in zip(active,values):outputs[lane].append(value)
   assert all(np.array_equal(np.asarray(a),b) for a,b in zip(outputs,cached))
   records=[[without_times(x) for x in t.records] for t in trackers]
   if reference is None:reference=records
   else:assert records==reference,'Estimator output/quality/reinitialization history differs under thread scheduling'
   rows.append(dict(trial=trial,mode=mode,lengths=lengths,condition_and_full_quality_records_exact=True,timings=timings))
   atomic_json(out/'progress.json',dict(completed_trials=len(rows),utc=time.time()))
finally:
 for f in files:f.close()
summary=[]
for mode in ['serial','parallel']:
 for lanes in [1,2]:
  values=[t['seconds'] for r in rows if r['mode']==mode for t in r['timings'] if t['tick']>=12 and t['active_lanes']==lanes]
  if values:summary.append(dict(mode=mode,active_lanes=lanes,n=len(values),p50_s=float(np.quantile(values,.5)),p95_s=float(np.quantile(values,.95))))
assert not torch.cuda.is_initialized()
atomic_json(out/'result.json',dict(passed=True,utc=time.time(),wall_s=time.time()-started,rows=rows,summary=summary,
 full_quality_except_elapsed_timers_and_condition_exact=True,formal_updates=0,new_physics=0,production_scheduling_changed=False,
 scope='Local CPU scheduling benchmark, not end-to-end throughput or success-rate evidence'))
print(json.dumps(summary))
