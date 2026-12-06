import json,time,importlib.util
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,h5py,torch
from visuotactile.sensor_feedback import OnlineGeometry,profile
from visuotactile.sensor_expert_bridge import ActorBridge
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
R=Path('outputs/visuotactile/run/ab_next_stage_20261203_01').resolve();O=R/'sensor_reinitialize_pilot01'
SOURCE=R/'staging/sensor_reinitialize_candidate.py'
spec=importlib.util.spec_from_file_location('candidate_reacquire',SOURCE);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
DATA=R/'correction_round01_recovery01/learning_cache_recovery01/A/state_data/data.json'
IDS=['layout10_train_28817028','r05_A_layout10_train_28817025_phase_transport','layout10_train_28817000','r01_B_291203100']
def worker(identity):
 torch.set_num_threads(1);began=time.time();data=json.loads(DATA.read_text());entry=data['entries'][identity]
 config=profile(R/'sensor_geometry_cache_correction_v1');observed=[];poses=[];qualities=[];seconds=[]
 with h5py.File(entry['path']) as f:
  metadata=json.loads(f.attrs['metadata_json']);online=OnlineGeometry(config,metadata);b=ActorBridge(online.calibration);tracker=m.ReinitializingTracker(online.calibration)
  g=f['episodes'][entry['episode']]
  for t in range(len(g['obs/step_id'])):
   started=time.perf_counter();prop=g['obs/proprio'][t];target=g['obs/actuator_target_rad'][t]
   image=np.concatenate([g['frames/rgb_u8'][t].astype(np.float32)/255.,g['frames/depth_m'][t]],axis=1)
   geom=b.robot_geometry(prop);obj,hole,q=tracker.update(image,g['frames/depth_valid'][t].astype(bool),b.camera_poses(geom),geom,t)
   b.advance(obj,hole,t);goal=b.goal(hole);actor=b.build(prop,target,obj,goal,geom)
   observed.append(np.r_[actor[87:137],float(q['lost']),min(q['stale_ticks'],60)/60.].astype(np.float32))
   poses.append([obj,hole,goal]);qualities.append(q);seconds.append(time.perf_counter()-started)
 np.savez_compressed(O/(identity+'.npz'),condition=np.asarray(observed),poses=np.asarray(poses),seconds=seconds,
    lost=np.asarray([q['lost'] for q in qualities]),stale=np.asarray([q['stale_ticks'] for q in qualities]))
 assert not torch.cuda.is_initialized()
 row=dict(identity=identity,frames=len(observed),wall_s=time.time()-began,reinitializations=tracker.reinitializations,
   lost_ticks=sum(q['lost'] for q in qualities),maximum_stale_ticks=max(q['stale_ticks'] for q in qualities),
   p50_s=float(np.quantile(seconds[12:],.5)),p95_s=float(np.quantile(seconds[12:],.95)),maximum_s=max(seconds),calibration=online.calibration)
 atomic_json(O/(identity+'.json'),row);return row
if __name__=='__main__':
 O.mkdir(exist_ok=False);began=time.time()
 atomic_json(O/'registration.json',dict(utc=began,identities=IDS,source_sha256=sha256(SOURCE),no_truth_input=True,no_new_physics=True,
   trigger='lost and stale>=5; at least12ticks between attempts; red>=40',acceptance='current CAD fit rmse<4mm,p90<6mm',workers=2,
   reason='Two old training histories long-lost plus two unchanged controls; diagnose recoverability before considering any new cache/training'))
 with ProcessPoolExecutor(max_workers=2) as pool:rows=list(pool.map(worker,IDS))
 atomic_json(O/'complete.json',dict(utc=time.time(),rows=rows,wall_s=time.time()-began,truth_scored=False,production_changed=False))
 print(json.dumps([dict(identity=x['identity'],attempts=len(x['reinitializations']),lost_ticks=x['lost_ticks'],max_stale=x['maximum_stale_ticks']) for x in rows]))
