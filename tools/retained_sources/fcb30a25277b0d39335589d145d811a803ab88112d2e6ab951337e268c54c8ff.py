"""Audit actual finite local-PPO counts, complete opportunities and frozen ancestry."""
import argparse,json,time
from pathlib import Path
import torch,numpy as np,h5py
from tools.ab_next_stage import read
from visuotactile.compact import sha256
from visuotactile.models.native_dp import load_residual
from visuotactile.training_resources import atomic_json

def audit(root):
 torch.set_num_threads(2);plan=read(root/'plan.json');done=read(root/'result.json')
 assert read(root/'project_exit.json')['children_reaped'] and read(root/'project_complete.json')['stages']==2
 assert done['software_complete'] and not done['final_test_opened']
 disabled=read(root/'expert_disabled.json');assert disabled['network_loaded'] is False and disabled['expert_action_calls']==0
 source=torch.load(plan['pair']['backend'],map_location='cpu',weights_only=False);assert sha256(plan['pair']['backend'])==plan['pair']['backend_sha256']
 ledger=read(root/'opportunity_ledger.json');opportunities=read(root/'opportunities.json')
 assert len(ledger)==len(opportunities)==plan['max_opportunities']==24
 assert all(x['state'] in ('legal_complete','illegal_initialization') for x in ledger)
 assert len({(x['round'],x['seed']) for x in ledger})==24
 total_actor=total_critic=0;rows=[];all_frames=all_active=0
 for round_index in range(1,4):
  folder=root/f'round_{round_index:02d}';receipt=read(folder/'learning.json');selected=[x for x in opportunities if x['round']==round_index]
  assert len(selected)==8 and {x['seed'] for x in selected}=={x['seed'] for x in plan['specs']}
  steps=receipt['steps'];actor_steps=[x for x in steps if x['actor_step_performed']]
  assert [x['critic_update'] for x in steps]==list(range(1,len(steps)+1))
  assert [x['actor_update'] for x in actor_steps]==list(range(1,len(actor_steps)+1))
  assert len(steps)==receipt['critic_updates'] and len(actor_steps)==receipt['actor_updates']
  assert all(1<=x['epoch']<=4 and x['critic_gradient_norm']>=0 for x in steps)
  assert all(x['actor_gradient_norm']>=0 and x['exact_behaviour_kl']<=plan['profile']['target_kl'] for x in actor_steps)
  assert receipt['stop'] in ('epoch_budget','registered_behaviour_kl_limit')
  total_actor+=len(actor_steps);total_critic+=len(steps)
  assert receipt['total_actor_updates']==total_actor and receipt['total_critic_updates']==total_critic
  frames=active=legal=successes=0;returns=[]
  for row in selected:
   path=Path(row['path']);result=read(path/'result.json');assert result==row['result'] and result['software_complete']
   assert row['behaviour_checkpoint_sha256']==sha256(root/f'policy_round_{round_index-1:02d}.pt')
   if not result['legal']:
    assert not (path/'onpolicy_training.pt').exists();continue
   legal+=1;successes+=bool(result['success']);assert not result['action_exhausted'] and not result['expert_shadow_computed']
   payload=torch.load(path/'onpolicy_training.pt',map_location='cpu',weights_only=False);assert sha256(path/'onpolicy_training.pt')==row['training_sha256']
   n=len(payload['reward']);assert n==result['steps']==row['training_frames'] and payload['complete']
   assert payload['features'].shape==(n,197) and payload['sample'].shape==(n,29) and payload['gate'].shape==(n,)
   assert all(torch.isfinite(v).all() for v in payload.values() if isinstance(v,torch.Tensor))
   with h5py.File(path/'numeric.h5') as f:
    tr=f['episode/transition'];assert np.all(tr['expert_shadow_command'][:]==0)
    assert torch.equal(payload['reward'],torch.from_numpy(np.asarray(tr['reward']).reshape(-1).copy()))
    assert torch.equal(payload['actual_target'],torch.from_numpy(np.asarray(tr['target_after_rad']).reshape(-1,29).copy()))
   a=int((payload['gate']>0).sum());assert a==row['active_gate_ticks'];active+=a;frames+=n;returns.append(float(payload['reward'].sum()))
  assert frames==receipt['training_frames'] and active==receipt['active_gate_ticks'] and legal==receipt['legal_episodes']
  state=torch.load(folder/'learner_state.pt',map_location='cpu',weights_only=False)
  for key,count in [('actor_optimizer',total_actor),('critic_optimizer',total_critic)]:
   assert len(state[key]['state'])==6 and all(int(x['step'])==count for x in state[key]['state'].values())
  assert all(torch.equal(value,source['model']['local_feedback_adapter.net.'+key]) for key,value in state['anchor'].items())
  checkpoint=root/f'policy_round_{round_index:02d}.pt';saved=torch.load(checkpoint,map_location='cpu',weights_only=False);load_residual(saved,'cpu')
  assert sha256(checkpoint)==state['deploy_checkpoint_sha256']
  assert saved['updates']==source['updates'] and saved['online_learning']['offline_updates_retained_as_ancestor_only']==source['updates']
  assert saved['online_learning']['actor_optimizer_updates']==total_actor and saved['online_learning']['critic_optimizer_updates']==total_critic
  assert saved['configuration']['base_sha256']==source['configuration']['base_sha256'] and saved['contract']==source['contract']
  assert all(torch.equal(v,saved['model'][key]) for key,v in source['model'].items() if not key.startswith('local_feedback_adapter.'))
  all_frames+=frames;all_active+=active
  rows.append(dict(round=round_index,opportunities=8,legal_complete=legal,illegal=8-legal,technical_unknown=0,training_successes=successes,training_frames=frames,active_gate_ticks=active,native_returns=returns,actor_updates=len(actor_steps),critic_updates=len(steps),positive_actor_updates=sum(x['actor_gradient_norm']>0 for x in actor_steps),positive_critic_updates=sum(x['critic_gradient_norm']>0 for x in steps),stop=receipt['stop'],checkpoint_sha256=sha256(checkpoint),inherited_tensors_exact=True))
 assert done['actor_updates']==total_actor and done['critic_updates']==total_critic
 assert done['checkpoint']==str(root/'policy_round_03.pt') and done['checkpoint_sha256']==sha256(done['checkpoint'])
 assert not torch.cuda.is_initialized()
 report=dict(complete=True,utc=time.time(),role=plan['role'],rounds=rows,actor_updates=total_actor,critic_updates=total_critic,training_frames=all_frames,active_gate_ticks=all_active,opportunities=24,legal_complete=sum(x['legal_complete'] for x in rows),illegal=sum(x['illegal'] for x in rows),technical_unknown=0,inherited_tensors_exact=True,anchor_exact=True,expert_network_loaded=False,checkpoint=done['checkpoint'],checkpoint_sha256=done['checkpoint_sha256'],frontend_sha256=plan['pair']['frontend_sha256'],final_test_opened=False,scope='Actual complete stochastic training opportunities and actual Adam actor/critic counts. No expert-label exposures or deterministic-development performance inferred; KL limit checked before each actor minibatch, not a guaranteed post-update global bound.')
 atomic_json(root/'learning_audit.json',report);print(json.dumps(report))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);audit(p.parse_args().root.resolve())
