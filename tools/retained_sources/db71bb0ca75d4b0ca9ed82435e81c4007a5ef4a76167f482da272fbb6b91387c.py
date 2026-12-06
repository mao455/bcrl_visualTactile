import json,time
from pathlib import Path
import numpy as np,h5py,torch
from visuotactile.sensor_expert_bridge import ActorBridge
from visuotactile.training_resources import atomic_json
R=Path('outputs/visuotactile/run/ab_next_stage_20261203_01');O=R/'sensor_reinitialize_pilot01'
d=json.loads((R/'correction_round01_recovery01/learning_cache_recovery01/A/state_data/data.json').read_text())
completed=json.loads((O/'complete.json').read_text());rows=[]
def stats(a):return dict(n=len(a),p50=float(np.quantile(a,.5)),p95=float(np.quantile(a,.95)),maximum=float(max(a))) if len(a) else dict(n=0)
for row in completed['rows']:
 i=row['identity'];entry=d['entries'][i];b=ActorBridge(row['calibration'])
 with h5py.File(entry['path']) as f:
  tr=f['episodes'][entry['episode']]['transition/diagnostics_before'];n=len(tr['object_pose_w'])
  origin=tr['base_pose_w'][0,:3]-np.asarray(row['calibration']['base_position_env'])
  truth=tr['object_pose_w'][:];truth[:,:3]-=origin;goal=tr['goal_pose_w'][:];goal[:,:3]-=origin
 near=np.asarray([np.linalg.norm(b.keypoints(a,True)-b.keypoints(c,True),axis=1).max()<=.06 for a,c in zip(truth,goal)])
 pair={}
 for label,path in [('original',R/'sensor_geometry_cache_correction_v1'/(i+'.npz')),('reinitialize',O/(i+'.npz'))]:
  with np.load(path) as z:pose=z['poses'][:n,0];condition=z['condition'];lost=z['lost'][:n]
  err=np.linalg.norm(pose[:,:3]-truth[:,:3],axis=1)*1000
  cosine=np.abs(np.sum(pose[:,3:]*truth[:,3:],axis=1)/(np.linalg.norm(pose[:,3:],axis=1)*np.linalg.norm(truth[:,3:],axis=1)))
  angle=2*np.arccos(cosine.clip(-1,1))*180/np.pi
  pair[label]=dict(position_mm=stats(err),near60_position_mm=stats(err[near]),near60_rotation_deg=stats(angle[near]),lost=int(lost.sum()))
 rows.append(dict(identity=i,**pair,reinitializations=row['reinitializations'],online_p50_s=row['p50_s'],online_p95_s=row['p95_s'],online_maximum_s=row['maximum_s']))
atomic_json(O/'score.json',dict(utc=time.time(),rows=rows,truth_scoring_only=True,physics_episodes=0,production_changed=False,
 scope='Two diagnosed training histories and two training controls; no closed-loop success or new-family generalization claim'))
print(json.dumps(rows))
