"""Score already-completed autonomous development sensor logs; truth never enters control."""
import argparse,json,time
from pathlib import Path
import numpy as np,h5py
from visuotactile.sensor_expert_bridge import ActorBridge
from visuotactile.training_resources import atomic_json
R=Path('outputs/visuotactile/run/ab_next_stage_20261203_01')
def stat(v):
 return dict(n=len(v),p50=float(np.quantile(v,.5)),p95=float(np.quantile(v,.95)),maximum=float(max(v))) if len(v) else dict(n=0)
def audit(variant):
 rows=[];groups={role:dict(errors=[],angles=[],near_errors=[],stale=[],times=[]) for role in 'AB'}
 for role in 'AB':
  pattern=f'sensor_eval_{role}_geometry_e08_attempt*' if variant=='rear8' else f'{variant}_eval_{role}_e60_attempt*'
  roots=[p for p in R.glob(pattern) if (p/'project_complete.json').exists()]
  assert len(roots)==1,(role,roots)
  root=roots[0];plan=json.loads((root/'plan.json').read_text())
  assert json.loads((root/'project_exit.json').read_text())['children_reaped']
  for case in plan['cases']:
   p=root/case['name'];result=json.loads((p/'result.json').read_text())
   assert result['software_complete'] and result['legal']
   key='sensor_geometry' if variant=='rear8' else 'frontend_sensor_geometry'
   full_log=json.loads((p/'native_inference_timing.json').read_text())
   log=full_log[key];n=result['steps'];samples=log['rows']
   if variant in ('dual_geometry','r02'):
    rear=full_log['sensor_geometry']
    assert log['profile']['sensor']==rear['profile'] and log['calibration']==rear['calibration']
    assert len(rear['rows'])==len(samples)==n
    for front_row,rear_row in zip(samples,rear['rows']):
     for field in ['tick','episode','condition','object_est','hole_est','goal_est','stage','near_count']:
      assert front_row[field]==rear_row[field],(role,case['spec']['seed'],front_row['tick'],field)
     fq={k:v for k,v in front_row['quality'].items() if k!='fit_s'}
     rq={k:v for k,v in rear_row['quality'].items() if k!='fit_s'}
     assert fq==rq,(role,case['spec']['seed'],front_row['tick'],'non_timing_quality')

   assert len(samples)==n and [v['tick'] for v in samples]==list(range(n))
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
   row=dict(role=role,seed=case['spec']['seed'],path=str(p),success=bool(result['success']),ticks=n,logged_current_geometry_every_tick=True,
      position_mm=stat(errors),rotation_deg=stat(angles),near60_position_mm=stat(errors[near]),
      near60_rotation_deg=stat(angles[near]),lost_ticks=sum(lost),max_stale=int(stale.max()),estimator_wall_s=stat(times))
   rows.append(row)
   for name,values in [('errors',errors),('angles',angles),('near_errors',errors[near]),('stale',stale),('times',times)]:groups[role][name].extend(values)
 summary=[dict(role=role,episodes=8,position_mm=stat(g['errors']),rotation_deg=stat(g['angles']),near60_position_mm=stat(g['near_errors']),max_stale=int(max(g['stale'])),estimator_wall_s=stat(g['times'])) for role,g in groups.items()]
 atomic_json(R/f'{variant}_online_geometry_audit.json',dict(utc=time.time(),variant=variant,rows=rows,summary=summary,truth_only_for_posthoc_scoring=True,dual_front_rear_all_actual_conditions_exact=variant in ('dual_geometry','r02'),
   quality_comparison='Every quality field exact except measured fit_s wall duration; conditions, poses, stage and clocks all exact',
   prior_audit_failure='attempt01 incorrectly required independent fit_s wall durations to be equal; original script and traceback retained',
   frame_alignment='Actual control observation t against transition diagnostics_before t, same environment origin',
   timing_scope='Logged tracker/bridge estimate from prepared CPU input, tick>=12; excludes packet transfer, neural policy and physics/render',
   final_test_opened=False))
 print(json.dumps(summary))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('variant',choices=['rear8','front_geometry','dual_geometry','r02']);audit(p.parse_args().variant)
