"""Validate all staged teacher streams against original recorded recurrent means."""
import json,time
from pathlib import Path
import numpy as np,h5py,torch
from tools.ab_next_stage import ROOT,PROJECT,read
from tools.tight_fresh_expert_counterfactual import load_model
from visuotactile.compact import sha256
from visuotactile.precision import state_fp32
from visuotactile.training_resources import atomic_json
@torch.no_grad()
def main():
 torch.set_num_threads(2);state_fp32();began=time.time();manifest=read(ROOT/'shadow_prefix_overlay_staged_v1/manifest.json');s=read(ROOT/'session.json');assert sha256(s['expert_checkpoint'])==manifest['expert_sha256']==s['expert_sha256'];model=load_model(Path(s['expert_checkpoint']),141,PROJECT);rows=[]
 for identity,entry in manifest['episodes'].items():
  assert sha256(entry['numeric'])==entry['numeric_sha256']
  with h5py.File(entry['numeric']) as f:
   tr=f['episode/transition'];actor=torch.from_numpy(tr['expert_actor_input_diagnostic'][:]);actual=torch.from_numpy(tr['expert_raw_policy_mean_before_clip'][:])
  assert (actor[:,-1]==50).all();state=model.get_default_rnn_state();pred=[]
  for x in actor:
   out=model(dict(is_train=False,prev_actions=None,obs=x[None],rnn_states=state));state=out['rnn_states'];pred.append(out['mus'][0])
  error=float((torch.stack(pred)-actual).abs().max());assert error<1e-4
  rows.append(dict(identity=identity,ticks=len(actor),full_recurrent_raw_max_abs=error,numeric_sha256=entry['numeric_sha256']));print(identity,error,flush=True)
 assert not torch.cuda.is_initialized();atomic_json(ROOT/'shadow_prefix_teacher_replay_v1.json',dict(complete=True,utc=time.time(),wall_s=time.time()-began,rows=rows,formal_updates=0,new_physics=0,labels_admitted=0,scope='All18 already recorded training teacher streams, true full recurrent history from tick0, CPU replay only; verifies original suggestions, does not establish execution outcome or student improvement'))
if __name__=='__main__':main()
