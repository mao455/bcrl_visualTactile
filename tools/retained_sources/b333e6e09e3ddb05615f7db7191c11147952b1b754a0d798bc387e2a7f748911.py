"""Unselected finite A/B local PPO worker; only runs an explicitly registered plan.

No expert network is loaded. Native reward is read after physical execution and
is used only by the learner. Deterministic deployment remains the original A/B
controller with the learned local MLP. Production code is not modified here.
"""
import argparse,copy,importlib.util,json,os,time
from pathlib import Path
import torch
from tools.ab_next_stage import read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json

HERE=Path(__file__).parent

def module(name):
 spec=importlib.util.spec_from_file_location(name,HERE/(name+'.py'));value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value

def save_torch(path,value):
 temporary=path.with_suffix(path.suffix+'.partial');assert not path.exists() and not temporary.exists();torch.save(value,temporary);os.replace(temporary,path)

def worker(root):
 from tools.tight_state import environment
 from visuotactile import state_benchmark,native_controller,expert
 from visuotactile.inference_planning import backend_planning_profile
 from visuotactile.models.native_dp import load_residual
 from visuotactile.native_evaluation import exit_completed_kit_worker
 from visuotactile.training_expansion import read_registry
 from scripts.tight_layout_20261116.pilot import geometry
 from tools.tight_machine_review import watchdog
 core=module('ppo_core_candidate');wrapper=module('controller_candidate')
 torch.set_num_threads(2);plan=read(root/'plan.json');session=read(root/'session.json');watchdog(root)
 assert plan['kind']=='finite_native_reward_local_ppo_v1' and plan['profile']==core.PROFILE
 gate=read(root/'actual_gpu_gate.json');assert gate['passed'] and gate['device']=='cuda:0' and gate['formal_updates']==0 and gate['new_physics']==0
 assert gate['checkpoint_sha256']==plan['pair']['backend_sha256']
 assert not plan['final_test_opened'] and plan['rounds']>0 and plan['rounds']<=3
 for path,digest in plan['source_sha256'].items():assert sha256(path)==digest,path
 pair=plan['pair'];assert sha256(pair['backend'])==pair['backend_sha256'] and sha256(pair['frontend'])==pair['frontend_sha256']
 source=torch.load(pair['backend'],map_location='cpu',weights_only=False)
 assert state_benchmark.dagger_policy_identity(source,pair['backend'])==pair
 assert backend_planning_profile(source,plan['K'])==plan['inference_planning']
 registry=read_registry(plan['training_expansion_registry']);assert len(plan['specs'])==8
 assert len({x['family'] for x in plan['specs']})==8
 for spec in plan['specs']:
  row=registry['families'][spec['family']]
  assert spec['split']=='train' and spec['cohort']=='dagger_train'
  assert spec['seed']==row['seed'] and spec['narrow_reset']==row['narrow_reset'] and spec['initial_configuration_sha256']==row['configuration_sha256']
 assert plan['optimizer']==dict(name='Adam',betas=[.9,.999],eps=1e-8,weight_decay=0.)
 class NoExpert:
  is_rnn=False;states=None
  intr_reward_coef_embd=torch.zeros((1,1),device='cpu')
  def reset(self):pass
  def get_action(self,*args,**kwargs):raise RuntimeError('Expert inference forbidden in online A/B learning')
 stub=NoExpert();old_factory=expert.create_expert
 def blocked_factory(*args,**kwargs):
  atomic_json(root/'expert_disabled.json',dict(utc=time.time(),network_loaded=False,expert_action_calls=0,permission=False,actor_diagnostic_placeholder='zeros140 plus inert embedding; never sent to A/B actor'))
  return stub,None
 expert.create_expert=blocked_factory
 try:app,env,player,lease=environment(root,evaluation=True,camera_content_validation=True,startup_diagnostics=True)
 finally:expert.create_expert=old_factory
 assert player is stub
 atomic_json(root/'initialization.json',dict(utc=time.time(),pid=os.getpid(),expert_network_loaded=False))
 original_prepare=state_benchmark.prepare
 def observed_prepare(env,isolated,spec,source,output):
  result=original_prepare(env,isolated,spec,source,output);geometry(env,output);return result
 state_benchmark.prepare=observed_prepare
 native_class=native_controller.ResidualController
 with lease.block():
  learner=load_residual(source,'cuda:0').requires_grad_(False);actor=learner.local_feedback_adapter.net.requires_grad_(True)
  frozen={k:v.detach().cpu().clone() for k,v in learner.state_dict().items() if not k.startswith('local_feedback_adapter.')}
  torch.manual_seed(plan['critic_seed']);critic=core.Critic().cuda();anchor=copy.deepcopy(actor).requires_grad_(False)
  optimizer=dict(betas=tuple(plan['optimizer']['betas']),eps=plan['optimizer']['eps'],weight_decay=plan['optimizer']['weight_decay'])
  actor_optimizer=torch.optim.Adam(actor.parameters(),lr=core.PROFILE['actor_lr'],**optimizer)
  critic_optimizer=torch.optim.Adam(critic.parameters(),lr=core.PROFILE['critic_lr'],**optimizer)
  noise=torch.Generator(device='cuda').manual_seed(plan['exploration_seed']);order=torch.Generator().manual_seed(plan['minibatch_seed'])
 total_actor=total_critic=0;round_rows=[];all_results=[]
 ledger=[dict(round=r,family=x['family'],seed=x['seed'],state='registered_not_started') for r in range(1,plan['rounds']+1) for x in plan['specs']]
 atomic_json(root/'opportunity_ledger.json',ledger)
 def deployment(round_index):
  payload={k:v for k,v in source.items() if k not in ('optimizer','rng','training_rng','sampler_rng')}
  payload['model']={k:v.detach().cpu().clone() for k,v in learner.state_dict().items()}
  payload['configuration']=copy.deepcopy(source['configuration'])
  payload['configuration']['online_learning_contract']=core.PROFILE
  payload['configuration']['selection']='Fixed online policy_round03; original supervised epoch/update metadata retained as ancestor age only; actual online actor/critic updates recorded separately'
  assert all(torch.equal(v,payload['model'][k]) for k,v in frozen.items())
  payload['online_learning']=dict(version=plan['kind'],round=round_index,actor_optimizer_updates=total_actor,critic_optimizer_updates=total_critic,profile=core.PROFILE,source_backend_sha256=pair['backend_sha256'],offline_updates_retained_as_ancestor_only=source['updates'],deterministic_deployment=True,critic_at_inference=False,expert_at_inference=False,source_plan_sha256=sha256(root/'plan.json'))
  path=root/f'policy_round_{round_index:02d}.pt';save_torch(path,payload);return path,payload
 checkpoint,saved=deployment(0)
 class PhysicalSink(list):
  def append(self,row):
   super().append(row)
   if len(self)==1 or len(self)%25==0:
    atomic_json(root/'batch_progress.json',dict(utc=time.time(),phase='actual_online_collection',round=round_index,identity=spec['identity'],completed_actual_transitions=len(self),last_step_id=row['tick']))
 for round_index in range(1,plan['rounds']+1):
  episodes=[];round_root=root/f'round_{round_index:02d}';round_root.mkdir(exist_ok=False)
  for template in plan['specs']:
   spec=copy.deepcopy(template);spec['identity']=f"online_{plan['role']}_r{round_index:02d}_s{spec['seed']}"
   output=round_root/spec['identity'];sink=PhysicalSink()
   entry=next(x for x in ledger if x['round']==round_index and x['family']==spec['family']);entry.update(state='started',utc=time.time(),path=str(output));atomic_json(root/'opportunity_ledger.json',ledger)
   native_controller.ResidualController=wrapper.controller_class(native_class,sink,noise,core.PROFILE,core)
   try:
    result=state_benchmark.trial(env,lease,output,spec,{},player,str(checkpoint),saved=saved,position=True,expert_checkpoint=session['expert_checkpoint'],expert_shadow=False,video=False,capture_dataset=False,scheduler_index_mode='host',planning_stride=plan['K'],actor_observation_provider=lambda packet:torch.zeros((1,140)))
   except BaseException as error:
    entry.update(state='technical_unknown',ended_utc=time.time(),observed_executions=len(sink),error=repr(error));atomic_json(root/'opportunity_ledger.json',ledger);raise
   finally:native_controller.ResidualController=native_class
   assert result['software_complete']
   entry.update(state='legal_complete' if result['legal'] else 'illegal_initialization',ended_utc=time.time(),success=bool(result['success']),observed_executions=len(sink));atomic_json(root/'opportunity_ledger.json',ledger)
   row=dict(round=round_index,identity=spec['identity'],family=spec['family'],seed=spec['seed'],path=str(output),result=result,behaviour_checkpoint_sha256=sha256(checkpoint))
   if result['legal']:
    assert not result['expert_shadow_computed'] and result['expert_shadow_placeholder_zero'] and not result['action_exhausted']
    assert len(sink)==result['steps'] and [x['tick'] for x in sink]==list(range(len(sink)))
    episode=dict(complete=True,identity=spec['identity'],family=spec['family'],**{key:torch.stack([x[key] for x in sink]) for key in ['features','sample','mean','log_prob','gate','reward','actual_target','requested']})
    # Independent original transition records bind the learner to actual post-action reward/targets.
    import h5py,numpy as np
    with h5py.File(output/'numeric.h5','r') as stream:
     tr=stream['episode/transition']
     actual_reward=torch.from_numpy(np.asarray(tr['reward']).reshape(-1).copy())
     actual_target=torch.from_numpy(np.asarray(tr['target_after_rad']).reshape(-1,29).copy())
     assert torch.equal(episode['reward'],actual_reward) and torch.equal(episode['actual_target'],actual_target)
     assert np.all(tr['expert_shadow_command'][:]==0)
    save_torch(output/'onpolicy_training.pt',episode);episodes.append(episode)
    row.update(training_frames=len(sink),active_gate_ticks=int((episode['gate']>0).sum()),native_reward_sum=float(episode['reward'].sum()),training_sha256=sha256(output/'onpolicy_training.pt'))
   else:assert not sink
   all_results.append(row);atomic_json(root/'opportunities.json',all_results)
  assert len(episodes)>0 and any((e['gate']>0).any() for e in episodes),'No active local-control samples; preserve opportunities and stop without replacement'
  with lease.block():
   actor.train();critic.train();batch=core.assemble(episodes,actor,critic,'cuda:0')
   before={k:v.detach().clone() for k,v in actor.state_dict().items()}
   receipt=core.optimize(actor,critic,anchor,actor_optimizer,critic_optimizer,batch,order)
   total_actor+=receipt['actor_updates'];total_critic+=receipt['critic_updates']
   assert all(torch.equal(v,learner.state_dict()[k].detach().cpu()) for k,v in frozen.items())
   receipt.update(utc=time.time(),round=round_index,legal_episodes=len(episodes),all_opportunities=8,training_frames=sum(len(e['reward']) for e in episodes),active_gate_ticks=sum(int((e['gate']>0).sum()) for e in episodes),actor_changed=any(not torch.equal(v,actor.state_dict()[k]) for k,v in before.items()),frozen_inherited_tensors_exact=True,total_actor_updates=total_actor,total_critic_updates=total_critic)
   atomic_json(round_root/'learning.json',receipt);round_rows.append(receipt)
   checkpoint,saved=deployment(round_index)
   save_torch(round_root/'learner_state.pt',dict(actor_optimizer=actor_optimizer.state_dict(),critic_optimizer=critic_optimizer.state_dict(),critic=critic.state_dict(),anchor=anchor.state_dict(),exploration_rng=noise.get_state(),minibatch_rng=order.get_state(),deploy_checkpoint_sha256=sha256(checkpoint),actual_actor_updates=total_actor,actual_critic_updates=total_critic))
   del batch,before;torch.cuda.empty_cache()
  atomic_json(root/'learning_progress.json',dict(utc=time.time(),round=round_index,rounds=plan['rounds'],actor_updates=total_actor,critic_updates=total_critic,checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint)))
 atomic_json(root/'result.json',dict(software_complete=True,utc=time.time(),rounds=round_rows,opportunities=len(all_results),legal_complete=sum(x['result']['legal'] for x in all_results),illegal=sum(not x['result']['legal'] for x in all_results),technical_unknown=0,actor_updates=total_actor,critic_updates=total_critic,checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint),expert_network_loaded=False,final_test_opened=False,scope='Stochastic on-policy training opportunities; not deterministic autonomous development or final performance. All failures/illegal opportunities retained; no outcome replacement.'))
 exit_completed_kit_worker(root)
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);worker(parser.parse_args().output.resolve())
