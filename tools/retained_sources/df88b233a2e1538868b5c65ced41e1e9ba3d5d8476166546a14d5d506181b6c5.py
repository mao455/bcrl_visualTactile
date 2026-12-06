"""Finite real-history sampling/update/load gate; discarded steps and no physics."""
import argparse,copy,importlib.util,json,time
from pathlib import Path
import torch
from tools.ab_next_stage import ROOT,read
from visuotactile.compact import sha256
from visuotactile.models.native_dp import load_residual
from visuotactile.native_data import residual_batch
from visuotactile.sensor_feedback import attach_records
from visuotactile.local_feedback_adapter import measured_gate,PROFILE,CENTER_PROFILE
from visuotactile.training_resources import atomic_json
HERE=Path(__file__).parent

def module(name):
 spec=importlib.util.spec_from_file_location(name,HERE/(name+'.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
class Timings:
 def begin(self,*args):return None
 def finish(self,*args):pass
class RecordedInputBase:
 def __init__(self,model,record,device):self.residual=model;self.record=record;self.device=device;self.state=None;self.timings=Timings()
 def prepare_feedback(self,packet,diagnostics=None):
  tick=int(packet['step_id'][0]);self.tick=tick
  return residual_batch([self.record],tick,tick+1,self.device)
 def finish_feedback(self,inputs,raw,state):
  self.state=state;t=self.tick;r=self.record
  return self.residual.compose_chain(r['base'][t:t+1].to(self.device),raw[:,0],r['gate'][t:t+1].to(self.device),r['limits'].to(self.device),previous=inputs['robot'][:,0,58:87])['u_exec'].cpu()
 def observe_execution(self,transition):pass

def check(checkpoint,out,device):
 from visuotactile.precision import state_fp32
 state_fp32();torch.set_num_threads(2);started=time.time();core=module('ppo_core_candidate');wrapper=module('controller_candidate')
 assert not out.exists();saved=torch.load(checkpoint,map_location='cpu',weights_only=False);cfg=saved['configuration'];profile=cfg['local_feedback_adapter']
 assert profile in (PROFILE,CENTER_PROFILE)
 rear=checkpoint.parent.parent;data=read(rear/'state_data/data.json');index=read(rear/'nominal/index.json')
 assert sha256(rear/'state_data/data.json')==index['data_sha256'] and index['base_sha256']==cfg['base_sha256']
 # Fixed deterministic candidate order, training split only; no validation or development.
 chosen=None
 for identity in sorted(data['splits']['train']):
  path=rear/'nominal'/(identity+'.pt');assert sha256(path)==index['episodes'][identity]['sha256']
  records={identity:torch.load(path,map_location='cpu',weights_only=False)};attach_records(records,data,cfg['sensor_geometry']);record=records[identity]
  mask=measured_gate(record['sensor_geometry'],profile)
  if len(mask)>=200 and int((mask>0).sum())>=100 and (mask==0).any():chosen=identity;break
 assert chosen is not None
 model=load_residual(saved,device).requires_grad_(False);frozen={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};sink=[]
 cls=wrapper.controller_class(RecordedInputBase,sink,torch.Generator(device=device).manual_seed(902),core.PROFILE,core)
 controller=cls(model,record,device);baseline=RecordedInputBase(model,record,device);diffs=[]
 for tick in range(len(record['robot'])):
  packet=dict(step_id=torch.tensor([tick]),episode_id=torch.tensor([31]));command=controller.act(packet)
  with torch.no_grad():
   inputs=baseline.prepare_feedback(packet);raw,state=model(inputs,baseline.state);mean_command=baseline.finish_feedback(inputs,raw,state)
  diffs.append((command-mean_command)[0])
  controller.observe_execution(dict(packet,target_after_rad=command,position_requested_rad=command,reward=torch.tensor([tick/len(record['robot'])])))
 assert len(sink)==len(record['robot']) and controller.online_pending is None
 assert all(torch.equal(v,model.state_dict()[k].detach().cpu()) for k,v in frozen.items())
 episode=dict(complete=True,**{key:torch.stack([x[key] for x in sink]) for key in ['features','sample','mean','log_prob','gate','reward']})
 active=episode['gate']>0;diff=torch.stack(diffs);assert torch.count_nonzero(diff[~active])==0 and (diff[active]!=0).any()
 actor=copy.deepcopy(model.local_feedback_adapter.net).requires_grad_(True);critic=core.Critic().to(device);anchor=copy.deepcopy(actor).requires_grad_(False)
 batch=core.assemble([episode],actor,critic,device)
 with torch.no_grad():
  mean=actor(episode['features'].to(device)).cpu();mean_error=float((mean-episode['mean']).abs().max());lp_error=float((core.log_prob(mean,episode['sample'],core.PROFILE['raw_std'])-episode['log_prob']).abs().max())
 result=core.optimize(actor,critic,anchor,torch.optim.Adam(actor.parameters(),lr=1e-5,eps=1e-8),torch.optim.Adam(critic.parameters(),lr=3e-4,eps=1e-8),batch,torch.Generator().manual_seed(903))
 assert result['actor_updates']>0 and result['critic_updates']>0
 updated=copy.deepcopy(saved);updated.pop('optimizer',None)
 for name,value in actor.state_dict().items():updated['model']['local_feedback_adapter.net.'+name]=value.detach().cpu().clone()
 updated['online_learning']=dict(version=core.PROFILE['version'],temporary_gate_only=True,formal_updates=0)
 reloaded=load_residual(updated,device)
 assert all(torch.equal(v,reloaded.state_dict()[k].detach().cpu()) for k,v in frozen.items() if not k.startswith('local_feedback_adapter.'))
 assert any(not torch.equal(v,reloaded.state_dict()[k].detach().cpu()) for k,v in frozen.items() if k.startswith('local_feedback_adapter.'))
 with torch.no_grad():
  predicted=reloaded.local_feedback_adapter.net(episode['features'].to(device));expected=actor(episode['features'].to(device));assert torch.equal(predicted,expected)
 if device.startswith('cuda'):torch.cuda.synchronize()
 atomic_json(out,dict(passed=True,utc=time.time(),wall_s=time.time()-started,checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint),source=chosen,frames=len(sink),device=device,active_gate_ticks=int(active.sum()),positive_gate_changed_ticks=int((diff[active].abs().amax(-1)>0).sum()),zero_gate_exact=True,arm_exploration_rms_rad=float(diff[active,:7].square().mean().sqrt()),hand_exploration_rms_rad=float(diff[active,7:].square().mean().sqrt()),command_abs_max_rad=float(diff.abs().max()),recorded_mean_batch_max_error=mean_error,recorded_logprob_batch_max_error=lp_error,discarded_actor_updates=result['actor_updates'],discarded_critic_updates=result['critic_updates'],stop=result['stop'],deployment_reload_exact=True,frozen_inherited_exact=True,formal_updates=0,new_physics=0,source_sha256={p.name:sha256(p) for p in [Path(__file__),HERE/'ppo_core_candidate.py',HERE/'controller_candidate.py']},scope='Actual frozen complete-parent residual and recorded causal nominal history; synthetic acknowledgment/reward for discarded software checks only. No perception or physics, not on-policy learning, not autonomous performance.'))
 print(json.dumps(dict(passed=True,frames=len(sink),device=device,mean_error=mean_error,logprob_error=lp_error)))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cpu',choices=['cpu','cuda:0']);args=p.parse_args()
 if args.device.startswith('cuda'):
  from visuotactile.state_resources import lease_for
  session=read(args.output.parent/'session.json')
  with lease_for(args.output.parent,deadline=session['training_deadline']).block():check(args.checkpoint,args.output,args.device)
 else:check(args.checkpoint,args.output,args.device)
