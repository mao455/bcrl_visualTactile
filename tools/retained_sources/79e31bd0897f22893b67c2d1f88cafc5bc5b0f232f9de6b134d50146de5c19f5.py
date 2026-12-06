"""Quantify paired physical divergence before either local adapter can act."""
import json,time
import h5py,numpy as np,torch
from tools.ab_next_stage import ROOT,read
from visuotactile.local_feedback_adapter import measured_gate
from visuotactile.training_resources import atomic_json

def first(mask):
 x=np.flatnonzero(mask);return int(x[0]) if len(x) else None

def main():
 torch.set_num_threads(2);rows=[]
 for role in 'AB':
  old=ROOT/f'local_feedback_r04_eval_{role}_e60_attempt01';new=ROOT/f'rear_reinitialize_r04_eval_{role}_attempt01'
  pa,pb=read(old/'plan.json'),read(new/'plan.json');assert pa['pairs']==pb['pairs']
  assert read(old/'project_exit.json')['children_reaped'] and read(new/'project_exit.json')['children_reaped']
  for case in pa['cases']:
   a=old/case['name'];b=new/case['name'];ra,rb=read(a/'result.json'),read(b/'result.json')
   if not all(r['software_complete'] and r['legal'] for r in [ra,rb]):continue
   logs=[read(p/'native_inference_timing.json')['sensor_geometry']['rows'] for p in [a,b]]
   gates=[measured_gate(torch.tensor([x['condition'] for x in log])).numpy() for log in logs];n=min(len(v) for v in gates);entry=first((gates[0][:n]>0)|(gates[1][:n]>0));stop=n if entry is None else entry
   assert all(not v[:stop].any() for v in gates)
   values=[]
   for p in [a,b]:
    with h5py.File(p/'numeric.h5') as f:
     tr=f['episode/transition'];before=tr['diagnostics_before'];obj=before['object_pose_w'][:stop,:3]-before['base_pose_w'][0,:3]
     values.append(dict(target=tr['target_after_rad'][:stop],q=before['joint_position_rad'][:stop],object=obj))
   delta={k:np.abs(values[0][k]-values[1][k]).max(-1) for k in ['target','q']};obj=np.linalg.norm(values[0]['object']-values[1]['object'],axis=1)
   rows.append(dict(role=role,seed=case['spec']['seed'],original_success=ra['success'],reinitialize_success=rb['success'],compared_zero_gate_prefix=stop,either_gate_first_tick=entry,first_target_diff_gt1e_minus6_rad=first(delta['target']>1e-6),first_q_diff_gt1e_minus6_rad=first(delta['q']>1e-6),first_object_diff_gt1mm=first(obj>.001),maximum_target_difference_rad=float(delta['target'].max()) if stop else None,maximum_object_difference_mm=float(obj.max()*1000) if stop else None))
 assert not torch.cuda.is_initialized();summary=[dict(role=role,pairs=sum(r['role']==role for r in rows),target_diverged_before_gate=sum(r['role']==role and r['first_target_diff_gt1e_minus6_rad'] is not None for r in rows),object_diverged_before_gate=sum(r['role']==role and r['first_object_diff_gt1mm'] is not None for r in rows)) for role in 'AB']
 atomic_json(ROOT/'zero_gate_pair_drift_v1.json',dict(utc=time.time(),rows=rows,summary=summary,new_physics=0,formal_updates=0,final_test_opened=False,scope='Same full checkpoint pair, observed original/reacquiring estimator runs. Both local gates are exactly zero throughout each compared prefix; frozen zero geometry embedding means estimates cannot directly affect policy output there on identical observations. Actual command/state divergence shows these paired physical trajectories are not exact counterfactual replays. This does not identify the source of divergence or prove estimator runtime has no indirect effect. Truth positions are offline diagnostics only.'))
 print(json.dumps(summary))
if __name__=='__main__':main()
