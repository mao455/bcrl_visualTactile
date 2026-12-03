"""Immutable RGB-D/FK geometry cache on original training/validation sources only."""
import copy,json,time,os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,h5py,torch
from visuotactile.sensor_expert_bridge import ActorBridge
from visuotactile.sensor_pose import RGBDTracker
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
ROOT=Path('outputs/visuotactile/run/ab_next_stage_20261203_01').resolve()
OUT=ROOT/'sensor_geometry_cache_v1'
CAL=Path('outputs/visuotactile/run/sensor_expert_20261202_01/development02/estimate_291202101/sensor_calibration.json').resolve()

def worker(task):
 identity,entry,split=task;torch.set_num_threads(1)
 began=time.time();cal=json.loads(CAL.read_text());actors=[];poses=[];lost=[];stale=[];times=[]
 if sha256(entry['path'])!=entry['source_sha256']:raise ValueError('Original source SHA changed: '+identity)
 with h5py.File(entry['path']) as f:
  meta=json.loads(f.attrs['metadata_json']);g=f['episodes'][entry['episode']]
  for key in ['joint_order','base_position_env','base_orientation_wxyz']:cal[key]=meta[key]
  cal['joint_limits_rad']=meta['joint_limits_rad'][0]
  cal['fixed_camera_poses']=[c['pos_env'][0]+c['quat_ros_wxyz'][0] for c in meta['cameras'][:2]]
  cal['intrinsics']=[c['intrinsics'][0] for c in meta['cameras']];cal['wrist']=meta['camera_rig']['wrist']
  b=ActorBridge(cal);tracker=RGBDTracker(cal)
  for t in range(len(g['obs/step_id'])):
   start=time.perf_counter();prop=g['obs/proprio'][t];target=g['obs/actuator_target_rad'][t]
   images=np.concatenate([g['frames/rgb_u8'][t].astype(np.float32)/255.,g['frames/depth_m'][t]],axis=1)
   geom=b.robot_geometry(prop);obj,hole,q=tracker.update(images,g['frames/depth_valid'][t].astype(bool),b.camera_poses(geom),geom,t)
   b.advance(obj,hole,t);goal=b.goal(hole)
   actors.append(b.build(prop,target,obj,goal,geom));poses.append([obj,hole,goal]);lost.append(q['lost']);stale.append(q['stale_ticks']);times.append(time.perf_counter()-start)
 actor=np.array(actors,dtype=np.float32)
 # 50 geometric actor fields, plus actual tracking validity and bounded age.
 condition=np.concatenate([actor[:,87:137],np.array(lost,dtype=np.float32)[:,None],np.minimum(stale,60)[:,None]/60.],axis=1).astype(np.float32)
 assert condition.shape==(entry['length'],52) and np.isfinite(condition).all()
 path=OUT/(identity+'.npz')
 np.savez_compressed(path,condition=condition,actor=actor,poses=np.array(poses),lost=np.array(lost),stale=np.array(stale),seconds=np.array(times))
 result=dict(identity=identity,split=split,frames=len(actor),source=entry['path'],source_sha256=entry['source_sha256'],
  cache=str(path),cache_sha256=sha256(path),calibration=cal,lost=sum(lost),maximum_stale_ticks=max(stale),
  wall_s=time.time()-began,estimator_p50_s=float(np.median(times[1:])),estimator_p95_s=float(np.percentile(times[1:],95)),utc=time.time())
 atomic_json(OUT/(identity+'.json'),result)
 return result

def main():
 OUT.mkdir(exist_ok=False);a=json.loads((ROOT/'restored72/A/state_data/data.json').read_text());b=json.loads((ROOT/'restored72/B/state_data/data.json').read_text())
 assert a['splits']==b['splits'];tasks=[]
 for split in ['train','validation']:
  for identity in a['splits'][split]:
   for key in ['path','source_sha256','episode','length']:assert a['entries'][identity][key]==b['entries'][identity][key]
   tasks.append((identity,a['entries'][identity],split))
 assert len(tasks)==78 and len(a['splits']['train'])==72
 atomic_json(OUT/'registration.json',dict(version='sensor_geometry_cache_v1',utc=time.time(),
  source=str(ROOT/'restored72'),train=a['splits']['train'],validation=a['splits']['validation'],
  calibration_source=str(CAL),calibration_sha256=sha256(CAL),estimator_sha256=sha256('visuotactile/sensor_pose.py'),bridge_sha256=sha256('visuotactile/sensor_expert_bridge.py'),
  fields='ActorBridge fields87:137 (50 geometric values), RGBDTracker lost flag, min(stale_ticks,60)/60',
  no_truth_inputs=True,expert_model_used=False,physics_episodes=0,test_opened=False,workers=2))
 done=[];errors=[];began=time.time()
 with ProcessPoolExecutor(max_workers=2) as pool:
  futures={pool.submit(worker,t):t[0] for t in tasks}
  for future in as_completed(futures):
   try:done.append(future.result())
   except Exception as error:errors.append(dict(identity=futures[future],error=repr(error)))
   atomic_json(OUT/'progress.json',dict(completed=len(done),failed=len(errors),total=len(tasks),elapsed_s=time.time()-began,utc=time.time()))
 if errors:
  atomic_json(OUT/'failed.json',dict(errors=errors,successful=done,utc=time.time()));raise RuntimeError('Sensor cache failures retained; do not silently drop source episodes')
 values=np.concatenate([np.load(OUT/(i+'.npz'))['condition'] for i in a['splits']['train']])
 mean=values.mean(0);std=values.std(0).clip(.005)
 np.savez_compressed(OUT/'normalization.npz',mean=mean,std=std)
 atomic_json(OUT/'complete.json',dict(episodes=done,train=72,validation=6,frames=sum(v['frames'] for v in done),
  normalization_population='All actual observed ticks of the72 training trajectories; validation excluded',
  normalization_sha256=sha256(OUT/'normalization.npz'),wall_s=time.time()-began,test_opened=False,utc=time.time()))
 print(json.dumps(dict(completed=len(done),wall_s=time.time()-began)))
if __name__=='__main__':main()
