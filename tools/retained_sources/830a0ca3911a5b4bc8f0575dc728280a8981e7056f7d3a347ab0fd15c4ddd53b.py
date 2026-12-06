"""Score already-completed autonomous development sensor logs; truth never enters control."""
import argparse,json,time
from pathlib import Path
import numpy as np,h5py,torch
from visuotactile.local_feedback_adapter import measured_gate
from visuotactile.sensor_expert_bridge import ActorBridge
from visuotactile.training_resources import atomic_json
R=Path('outputs/visuotactile/run/ab_next_stage_20261203_01')
def stat(v):
 return dict(n=len(v),p50=float(np.quantile(v,.5)),p95=float(np.quantile(v,.95)),maximum=float(max(v))) if len(v) else dict(n=0)
def audit(variant):
 rows=[];groups={(role,cohort):dict(errors=[],angles=[],near_errors=[],stale=[],times=[]) for role in 'AB' for cohort in ['old8','fresh8']}
 for role in 'AB':
  pattern=f'frozen_feature_training01_local_eval_{role}_e60_attempt*'
  roots=[p for p in R.glob(pattern) if (p/'project_complete.json').exists()]
  assert len(roots)==1,(role,roots)
  root=roots[0];plan=json.loads((root/'plan.json').read_text())
  assert json.loads((root/'project_exit.json').read_text())['children_reaped']
  for case in plan['cases']:
   p=root/case['name'];result=json.loads((p/'result.json').read_text());cohort='old8' if case['spec']['seed']<291204000 else 'fresh8'
   assert result['software_complete']
   if not result['legal']:continue
   key='sensor_geometry'
   full_log=json.loads((p/'native_inference_timing.json').read_text())
   log=full_log[key];n=result['steps'];samples=log['rows']
   assert len(samples)==n and [v['tick'] for v in samples]==list(range(n))
   from visuotactile.local_feedback_adapter import CENTER_PROFILE
   conditions=torch.tensor([x['condition'] for x in samples]);gates=measured_gate(conditions,CENTER_PROFILE).numpy()
   assert ((gates>=0)&(gates<=1)).all()
   calibration=log['calibration'];bridge=ActorBridge(calibration)
   estimated=np.asarray([x['object_est'] for x in samples]);stale=np.asarray([x['quality']['stale_ticks'] for x in samples])
   with h5py.File(p/'numeric.h5') as f:
    tr=f['episode/transition/diagnostics_before'];origin=tr['base_pose_w'][0,:3]-np.asarray(calibration['base_position_env'])
    truth=tr['object_pose_w'][:];truth[:,:3]-=origin
    goal=tr['goal_pose_w'][:];goal[:,:3]-=origin
   assert len(truth)==n
   errors=np.linalg.norm(estimated[:,:3]-truth[:,:3],axis=1)*1000
   cosine=np.abs(np.sum(estimated[:,3:]*truth[:,3:],axis=1)/(np.linalg.norm(estimated[:,3:],axis=1)*np.linalg.norm(truth[:,3:],axis=1)))
   angles=2*np.arccos(np.clip(cosine,-1,1))*180/np.pi
   distance=np.asarray([np.linalg.norm(bridge.keypoints(a,True)-bridge.keypoints(b,True),axis=1).max() for a,b in zip(truth,goal)])
   near=distance<=.06;lost=[x['quality']['lost'] for x in samples];times=[x['wall_s'] for x in samples[12:]]
   row=dict(role=role,cohort=cohort,seed=case['spec']['seed'],path=str(p),success=bool(result['success']),ticks=n,logged_current_geometry_every_tick=True,
      position_mm=stat(errors),rotation_deg=stat(angles),near60_position_mm=stat(errors[near]),
      gate_positive_ticks=int((gates>0).sum()),gate_full_ticks=int((gates==1).sum()),
      reinitialization_attempts=[x['quality']['reinitialization_attempt'] for x in samples if 'reinitialization_attempt' in x['quality']],
      gate_first_tick=int(np.flatnonzero(gates>0)[0]) if (gates>0).any() else None,
      gate_scope='Reconstructed from every actual online52 condition using deployed CENTER_PROFILE; no truth gate', gate_profile=CENTER_PROFILE,
      near60_rotation_deg=stat(angles[near]),lost_ticks=sum(lost),max_stale=int(stale.max()),estimator_wall_s=stat(times))
   rows.append(row)
   for name,values in [('errors',errors),('angles',angles),('near_errors',errors[near]),('stale',stale),('times',times)]:groups[role,cohort][name].extend(values)
 summary=[dict(role=role,cohort=cohort,legal_episodes=sum(x['role']==role and x['cohort']==cohort for x in rows),registered_opportunities=8,position_mm=stat(g['errors']),rotation_deg=stat(g['angles']),near60_position_mm=stat(g['near_errors']),max_stale=int(max(g['stale'])) if g['stale'] else None,estimator_wall_s=stat(g['times'])) for (role,cohort),g in groups.items()]
 atomic_json(R/'frozen_feature_training01_local_online_geometry_audit.json',dict(utc=time.time(),variant=variant,rows=rows,summary=summary,truth_only_for_posthoc_scoring=True,frontend_sensor_geometry_absent=True,
   gate_uses_native_truth=False,
   frame_alignment='Actual control observation t against transition diagnostics_before t, same environment origin',
   timing_scope='Logged tracker/bridge estimate from prepared CPU input, tick>=12; excludes packet transfer, neural policy and physics/render',
   final_test_opened=False))
 print(json.dumps(summary))
if __name__=='__main__':
 audit('frozen_feature_training01_local')
