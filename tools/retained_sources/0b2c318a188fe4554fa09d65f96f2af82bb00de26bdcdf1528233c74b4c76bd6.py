"""Discarded CPU hook/likelihood check on real full histories; no on-policy claims."""
import importlib.util,json,time,copy
from pathlib import Path
import torch
from tools.ab_next_stage import ROOT,read
from visuotactile.compact import sha256
from visuotactile.models.native_dp import load_residual
from visuotactile.native_data import residual_batch
from visuotactile.sensor_feedback import attach_records
from visuotactile.training_resources import atomic_json
HERE=Path(__file__).parent

def module(name):
 spec=importlib.util.spec_from_file_location(name,HERE/(name+'.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
core=module('ppo_core_candidate');wrapper=module('controller_candidate')
class Timings:
 def begin(self,*args):return None
 def finish(self,*args):pass
class RecordedInputBase:
 def __init__(self,model,record):self.residual=model;self.record=record;self.state=None;self.timings=Timings()
 def prepare_feedback(self,packet,diagnostics=None):
  tick=int(packet['step_id'][0]);self.tick=tick
  return residual_batch([self.record],tick,tick+1,'cpu')
 def finish_feedback(self,inputs,raw,state):
  self.state=state;t=self.tick
  return self.residual.compose_chain(self.record['base'][t:t+1],raw[:,0],self.record['gate'][t:t+1],self.record['limits'],previous=inputs['robot'][:,0,58:87])['u_exec']
 def observe_execution(self,transition):pass

def main():
 torch.set_num_threads(2);rows=[];started=time.time()
 for role in 'AB':
  root=ROOT/f'frozen_feature_training01_local_{role}_e60_attempt01';reg=read(root/'registration.json');rear=root/role/'backend'/role
  identity=reg['actual_new_ids'][0];path=rear/'nominal'/(identity+'.pt')
  assert sha256(path)==read(rear/'nominal/index.json')['episodes'][identity]['sha256']
  records={identity:torch.load(path,map_location='cpu',weights_only=False)}
  attach_records(records,read(rear/'state_data/data.json'),reg['sensor']);record=records[identity]
  checkpoint=rear/'training/comparison_epoch_60.pt';model=load_residual(torch.load(checkpoint,map_location='cpu',weights_only=False),'cpu').requires_grad_(False)
  frozen={k:v.clone() for k,v in model.state_dict().items()};sink=[]
  cls=wrapper.controller_class(RecordedInputBase,sink,torch.Generator().manual_seed(902),core.PROFILE,core)
  controller=cls(model,record);baseline=RecordedInputBase(model,record);command_diffs=[]
  for tick in range(len(record['robot'])):
   packet=dict(step_id=torch.tensor([tick]),episode_id=torch.tensor([31]));command=controller.act(packet)
   with torch.no_grad():
    inputs=baseline.prepare_feedback(packet);raw,state=model(inputs,baseline.state);mean_command=baseline.finish_feedback(inputs,raw,state)
   command_diffs.append((command-mean_command)[0])
   # Synthetic acknowledgment and rewards solely for discarded software arithmetic.
   controller.observe_execution(dict(packet,target_after_rad=command,position_requested_rad=command,reward=torch.tensor([tick/len(record['robot'])])))
  assert len(sink)==len(record['robot']) and controller.online_pending is None
  assert all(torch.equal(v,model.state_dict()[k]) for k,v in frozen.items())
  episode=dict(complete=True,**{key:torch.stack([x[key] for x in sink]) for key in ['features','sample','log_prob','gate','reward']})
  actor=copy.deepcopy(model.local_feedback_adapter.net).requires_grad_(True);critic=core.Critic();anchor=copy.deepcopy(actor).requires_grad_(False)
  diff=torch.stack(command_diffs);active=episode['gate']>0
  assert torch.count_nonzero(diff[~active])==0 and (diff[active]!=0).any()
  projection=dict(active_ticks=int(active.sum()),positive_gate_changed_ticks=int((diff[active].abs().amax(-1)>0).sum()),zero_gate_exact=True,arm_rms_rad=float(diff[active,:7].square().mean().sqrt()),hand_rms_rad=float(diff[active,7:].square().mean().sqrt()),command_abs_p95_rad=float(torch.quantile(diff[active].abs().flatten(),.95)),max_abs_rad=float(diff.abs().max()))
  batch=core.assemble([episode],actor,critic,'cpu')
  result=core.optimize(actor,critic,anchor,torch.optim.Adam(actor.parameters(),lr=1e-5,eps=1e-8),torch.optim.Adam(critic.parameters(),lr=3e-4,eps=1e-8),batch,torch.Generator().manual_seed(903))
  rows.append(dict(role=role,source=identity,exploration_projection=projection,frames=len(sink),active_gate_ticks=int((episode['gate']>0).sum()),frozen_model_exact=True,discarded_actor_updates=result['actor_updates'],discarded_critic_updates=result['critic_updates'],stop=result['stop'],checkpoint_sha256=sha256(checkpoint)))
 assert not torch.cuda.is_initialized()
 atomic_json(ROOT/'residual_online01_real_controller_projection_cpu.json',dict(passed=True,utc=time.time(),wall_s=time.time()-started,rows=rows,formal_updates=0,new_physics=0,scope='Actual trained residual and full recorded causal nominal histories through staged collection hook. Acknowledgment/reward are synthetic software checks; inputs are teacher-forced, not on-policy trajectories. Temporary optimizer states discarded. Native perception and physical action/reward remain unverified.'))
 print(json.dumps(rows))
if __name__=='__main__':main()
