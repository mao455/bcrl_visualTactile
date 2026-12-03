"""Score frozen train/validation estimates against diagnostics; never supplies truth to policy."""
import json,time
from pathlib import Path
import numpy as np,h5py,torch
from visuotactile.sensor_expert_bridge import ActorBridge,rotation
from visuotactile.native_data import visual_records
from visuotactile.anchor_sampling import supervision_rows
from visuotactile.training_resources import atomic_json
R=Path('outputs/visuotactile/run/ab_next_stage_20261203_01');C=R/'sensor_geometry_reinitialize_v1'
D=R/'correction_round01_recovery01/learning_cache_recovery01/A/state_data'
d=json.loads((D/'data.json').read_text());complete=json.loads((C/'complete.json').read_text())
torch.set_num_threads(2);assert not torch.cuda.is_initialized()
records=visual_records(D,d['splits']['train']+d['splits']['validation'],'G00',device='cpu',target_window_contract='recovery_onset_commit12_v1')
rows=[];samples=[]
def stat(v):
 return dict(n=len(v),p50=float(np.quantile(v,.5)),p95=float(np.quantile(v,.95)),maximum=float(max(v))) if len(v) else dict(n=0)
for row in complete['episodes']:
 identity=row['identity'];entry=d['entries'][identity];bridge=ActorBridge(row['calibration'])
 with np.load(row['cache']) as z:poses=z['poses'];lost=z['lost'];stale=z['stale']
 with h5py.File(entry['path']) as f:
  g=f['episodes'][entry['episode']];tr=g['transition/diagnostics_before'];n=len(tr['object_pose_w'])
  origin=tr['base_pose_w'][0,:3]-np.asarray(row['calibration']['base_position_env'])
  truth=tr['object_pose_w'][:];truth[:,:3]-=origin
  hole=tr['hole_pose_w'][:];hole[:,:3]-=origin
  goal=tr['goal_pose_w'][:];goal[:,:3]-=origin
 assert len(poses)==len(records[identity]['robot']) and len(poses)>=n
 est=poses[:n,0];err=np.linalg.norm(est[:,:3]-truth[:,:3],axis=1)*1000
 dot=np.abs(np.sum(est[:,3:]*truth[:,3:],axis=1)/(np.linalg.norm(est[:,3:],axis=1)*np.linalg.norm(truth[:,3:],axis=1)))
 angle=2*np.arccos(np.clip(dot,-1,1))*180/np.pi
 hole_err=np.linalg.norm(poses[:n,1,:3]-hole[:,:3],axis=1)*1000
 distance=np.asarray([np.linalg.norm(bridge.keypoints(a,True)-bridge.keypoints(b,True),axis=1).max() for a,b in zip(truth,goal)])
 mask,_=supervision_rows(records[identity]);valid=mask[:n].numpy()
 near=distance<=.06;entry15=distance<=.015
 out=dict(identity=identity,split=row['split'],new_correction=identity in d['aggregation']['new_training_ids'],frames=n,
  object_position_mm=stat(err),object_rotation_deg=stat(angle),hole_position_mm=stat(hole_err),
  near60_position_mm=stat(err[near]),near15_position_mm=stat(err[entry15]),legal_position_mm=stat(err[valid]),
  legal_near60_position_mm=stat(err[valid&near]),lost_ticks=int(lost[:n].sum()),max_stale=int(stale[:n].max()))
 rows.append(out);samples.append(dict(split=row['split'],new=out['new_correction'],err=err,angle=angle,hole=hole_err,near=near,entry15=entry15,valid=valid))
summary=[]
for population in ['train','validation','new_corrections']:
 chosen=[s for s in samples if s['new']] if population=='new_corrections' else [s for s in samples if s['split']==population]
 for phase in ['all','near60','near15','legal_near60']:
  errors=[];angles=[]
  for s in chosen:
   m=np.ones(len(s['err']),dtype=bool) if phase=='all' else s['near'] if phase=='near60' else s['entry15'] if phase=='near15' else s['valid']&s['near']
   errors.extend(s['err'][m]);angles.extend(s['angle'][m])
  summary.append(dict(population=population,phase=phase,position_mm=stat(errors),rotation_deg=stat(angles)))
assert not torch.cuda.is_initialized()
atomic_json(R/'sensor_geometry_reinitialize_accuracy.json',dict(utc=time.time(),episodes=rows,summary=summary,truth_used_only_for_scoring=True,policy_or_cache_changed=False,
 alignment='Cache current observation t against diagnostics_before transition t; any terminal observation without transition excluded',
 near_scope='Native reward keypoint geometry to actual current goal before action; all-stage proximity, not strict first-entry funnel',final_test_opened=False))
print(json.dumps(summary))
