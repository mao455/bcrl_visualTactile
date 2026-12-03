"""Offline one-step geometry intervention on the actual estimated LSTM history."""
import copy,json
from pathlib import Path
import numpy as np,h5py,torch
from tools.tight_fresh_expert_counterfactual import load_model
from visuotactile.sensor_expert_bridge import ActorBridge
from visuotactile.precision import state_fp32
from visuotactile.training_resources import atomic_json
from tools.sensor_expert_report import csv_write

@torch.no_grad()
def run():
    torch.set_num_threads(2);state_fp32()
    root=Path('outputs/visuotactile/run/sensor_expert_20261202_01/development02/estimate_291202101')
    records=json.loads((root/'estimates.json').read_text());bridge=ActorBridge(json.loads((root/'sensor_calibration.json').read_text()))
    model=load_model(Path('pretrained_assembly/tight_insertion/model.pth'),141,Path.cwd())
    with h5py.File(root/'numeric.h5') as f:
        t=f['episode/transition'];obs=f['episode/obs']
        actual=t['expert_raw_policy_mean_before_clip'][:];proprio=obs['proprio'][:];target=obs['actuator_target_rad'][:]
        actor=t['expert_actor_input_diagnostic'][:];before=t['diagnostics_before'];truth=before['object_pose_w'][:];hole=before['hole_pose_w'][:]
    states=model.get_default_rnn_state();rows=[];errors=[]
    for i,r in enumerate(records):
        baseline=model(dict(is_train=False,prev_actions=None,obs=torch.from_numpy(actor[i:i+1]),rnn_states=copy.deepcopy(states)))
        errors.append(float(np.abs(baseline['mus'][0].numpy()-actual[i]).max()))
        bridge.stage=r['stage'];clean=bridge.build(proprio[i],target[i],truth[i],bridge.goal(hole[i]))
        alt=torch.from_numpy(np.r_[clean,np.float32(50.)][None].astype(np.float32))
        diagnostic=model(dict(is_train=False,prev_actions=None,obs=alt,rnn_states=copy.deepcopy(states)))
        delta=(baseline['mus'].clamp(-1,1)-diagnostic['mus'].clamp(-1,1))[0].numpy()
        rows.append(dict(tick=i,geometry_position_mm=float(np.linalg.norm(np.array(r['object_est'])[:3]-truth[i,:3])*1000),
            clipped_arm_max_abs=float(np.abs(delta[:7]).max()),clipped_hand_max_abs=float(np.abs(delta[7:]).max())))
        states=baseline['rnn_states']
    result=dict(replay_max_abs=max(errors),passed=max(errors)<1e-4,episode=str(root),ticks=len(rows),
        scope='One-step object+fixture geometry correction at the same estimated stage and identical actual estimated-history LSTM state. Diagnostic only; no action executed, no truth-stage substitution.',
        first_action_difference_gt_point2=next((r['tick'] for r in rows if max(r['clipped_arm_max_abs'],r['clipped_hand_max_abs'])>.2),None),
        first_geometry_error_gt5mm=next((r['tick'] for r in rows if r['geometry_position_mm']>5),None))
    out=Path('research_docs/evidence/sensor_expert_20261202_01');atomic_json(out/'sensitivity.json',result)
    if not result['passed']:raise RuntimeError('Full-history replay failed; do not interpret intervention')
    csv_write(out/'sensitivity.csv',rows);print(result)
if __name__=='__main__':run()
