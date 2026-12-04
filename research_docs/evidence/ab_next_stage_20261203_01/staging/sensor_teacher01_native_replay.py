"""Independently replay all eight actual sensor-conditioned native teacher streams."""
import json,time
from pathlib import Path
import h5py,numpy as np,torch
from tools.ab_next_stage import ROOT,PROJECT,read
from tools.tight_fresh_expert_counterfactual import load_model
from visuotactile.compact import sha256
from visuotactile.precision import state_fp32
from visuotactile.training_resources import atomic_json
@torch.no_grad()
def main():
 torch.set_num_threads(2);state_fp32();began=time.time();s=read(ROOT/'session.json');assert sha256(s['expert_checkpoint'])==s['expert_sha256'];model=load_model(Path(s['expert_checkpoint']),141,PROJECT);source=ROOT/'sensor_teacher_round01_attempt01/learning_data_attempt01';data=read(source/'A/state_data/data.json');numeric={r:torch.load(source/r/'state_data/numeric.pt',map_location='cpu',weights_only=False) for r in 'AB'};rows=[]
 for identity in data['aggregation']['new_training_ids']:
  entry=data['entries'][identity];path=Path(entry['path']);assert sha256(path)==entry['source_sha256']
  with h5py.File(path.parent.parent/'numeric.h5') as f,h5py.File(path) as compact:
   tr=f['episode/transition'];actor=torch.from_numpy(tr['expert_actor_input_diagnostic'][:]);actual=torch.from_numpy(tr['expert_raw_policy_mean_before_clip'][:]);target=torch.from_numpy(tr['target_after_rad'][:]);submitted=torch.from_numpy(tr['submitted_action'][:]);c=compact['episodes'][identity]
   assert torch.equal(actual,torch.from_numpy(c['transition/expert_raw_policy_mean_before_clip'][:]))
   assert (actor[:,-1]==50).all();state=model.get_default_rnn_state();pred=[]
   for x in actor:
    out=model(dict(is_train=False,prev_actions=None,obs=x[None],rnn_states=state));state=out['rnn_states'];pred.append(out['mus'][0])
   predicted=torch.stack(pred);error=float((predicted-actual).abs().max());assert error<1e-4
   clipped=float((actual.clamp(-1,1)-submitted).abs().max());assert clipped==0
   for role in 'AB':
    row=numeric[role]['records'][identity];assert torch.equal(row['command'],target) and torch.equal(row['u_expert'],target)
    assert row['supervision_mask'].all() and torch.equal(row['q_reached'],torch.from_numpy(tr['diagnostics_after/joint_position_rad'][:]))
  rows.append(dict(identity=identity,ticks=len(actor),full_recurrent_raw_max_abs=error,clipped_native_submission_max_abs=clipped,compact_raw_mean_exact=True,aggregate_u_expert_equals_actual_target_after=True,aggregate_q_reached_equals_actual_post_step=True,source_sha256=entry['source_sha256']));print(identity,error,flush=True)
 assert not torch.cuda.is_initialized();atomic_json(ROOT/'sensor_teacher01_native_replay.json',dict(complete=True,utc=time.time(),wall_s=time.time()-began,rows=rows,formal_updates=0,new_physics=0,original_sources_unchanged=True,scope='All8 executed actual sensor-actor141 continuous1024LSTM teacher histories from tick0. Native normalized means/submissions and processed radian training labels verified separately; no new labels or success claim.'))
if __name__=='__main__':main()
