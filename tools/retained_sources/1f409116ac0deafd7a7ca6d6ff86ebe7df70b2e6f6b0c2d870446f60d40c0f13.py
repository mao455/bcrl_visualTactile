import json,time,copy
from pathlib import Path
import numpy as np
import h5py,torch
from visuotactile.sensor_expert_bridge import ActorBridge
from visuotactile.sensor_pose import RGBDTracker
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
ROOT=Path('outputs/visuotactile/run/ab_next_stage_20261203_01')
calibration_source=Path('outputs/visuotactile/run/sensor_expert_20261202_01/development02/estimate_291202101/sensor_calibration.json')
source=ROOT/'restored72/A/state_data/data.json';data=json.loads(source.read_text());identity=data['splits']['train'][0];entry=data['entries'][identity]
out=ROOT/'sensor_geometry_pilot';out.mkdir(exist_ok=False)
torch.set_num_threads(2)
calibration=json.loads(calibration_source.read_text())
with h5py.File(entry['path']) as f:
 metadata=json.loads(f.attrs['metadata_json']);g=f['episodes'][entry['episode']]
 for k in ['joint_order','base_position_env','base_orientation_wxyz']:calibration[k]=metadata[k]
 calibration['joint_limits_rad']=metadata['joint_limits_rad'][0]
 calibration['fixed_camera_poses']=[c['pos_env'][0]+c['quat_ros_wxyz'][0] for c in metadata['cameras'][:2]]
 calibration['intrinsics']=[c['intrinsics'][0] for c in metadata['cameras']]
 calibration['wrist']=metadata['camera_rig']['wrist']
 bridge=ActorBridge(calibration);tracker=RGBDTracker(calibration);actors=[];poses=[];quality=[];seconds=[]
 for tick in range(len(g['obs/step_id'])):
  start=time.perf_counter();prop=g['obs/proprio'][tick];target=g['obs/actuator_target_rad'][tick]
  images=np.concatenate([g['frames/rgb_u8'][tick].astype(np.float32)/255.,g['frames/depth_m'][tick]],axis=1)
  geometry=bridge.robot_geometry(prop)
  obj,hole,q=tracker.update(images,g['frames/depth_valid'][tick],bridge.camera_poses(geometry),geometry,tick)
  bridge.advance(obj,hole,tick);goal=bridge.goal(hole)
  actors.append(bridge.build(prop,target,obj,goal,geometry));poses.append([obj,hole,goal]);quality.append(q);seconds.append(time.perf_counter()-start)
  if tick%50==0:atomic_json(out/'progress.json',dict(tick=tick,identity=identity,utc=time.time()))
np.savez_compressed(out/'sensor_features.npz',actor=np.array(actors),poses=np.array(poses),seconds=np.array(seconds),lost=np.array([x['lost'] for x in quality]))
atomic_json(out/'result.json',dict(identity=identity,source=entry['path'],source_sha256=sha256(entry['path']),
 calibration_source=str(calibration_source),calibration_source_sha256=sha256(calibration_source),
 calibration=calibration,frames=len(actors),finite=bool(np.isfinite(actors).all()),lost=sum(q['lost'] for q in quality),
 stale_max=max(q['stale_ticks'] for q in quality),wall_s=sum(seconds),p50_s=float(np.median(seconds[1:])),p95_s=float(np.percentile(seconds[1:],95)),
 inputs='Real stored RGB-D, encoders, actual prior targets, static calibration/CAD; no object/hole/goal truth or expert features',
 scope='Read-only training-source geometry preprocessing pilot; no policy updates and no autonomous success result',utc=time.time()))
print(json.dumps(json.loads((out/'result.json').read_text())))
