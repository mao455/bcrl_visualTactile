"""Staged PPO for the existing sensor-local A/B MLP; no expert or new deployed actor.

Only complete finite-horizon episodes enter a batch. Native time-limit endings
are terminal for this explicitly episodic objective. Policy log probabilities
refer to the sampled pre-gate local raw correction, before unchanged projection.
"""
import copy,math
import torch
from torch import nn

PROFILE=dict(version='finite_native_reward_local_ppo_v1',
 actor='existing current197 local MLP; all original A/B front/rear parameters frozen',
 observations='existing allowed measured geometry/proprioception/nominal/parent raw only',
 reward='actual native post-action reward, training only, multiplied by0.001',
 reward_scale=.001,gamma=.99,gae_lambda=.95,raw_std=.1,
 action='Gaussian local raw correction, then unchanged measured gate and native reachable position map',
 deployment='existing deterministic MLP mean, no sampling/critic/expert/truth',
 actor_lr=1e-5,critic_lr=3e-4,clip_epsilon=.1,target_kl=.02,
 epochs=4,minibatch=256,gradient_clip=1.,initial_anchor_kl_weight=.02,
 initial_anchor_kl_reduction='mean over29 joints',
 critic='197->256tanh->256tanh->1, current allowed actor features only',
 finite_horizon='all observed episode endings including native timeout have zero bootstrap; no partial episodes',
 actor_mask='measured local gate strictly positive; critic learns every actual tick')

class Critic(nn.Module):
 def __init__(self):
  super().__init__();self.net=nn.Sequential(nn.Linear(197,256),nn.Tanh(),nn.Linear(256,256),nn.Tanh(),nn.Linear(256,1))
  nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
 def forward(self,features):return self.net(features).squeeze(-1)

def log_prob(mean,sample,std=.1):
 if mean.shape!=sample.shape or mean.shape[-1]!=29 or std<=0:raise ValueError('Gaussian correction shape/std mismatch')
 return (-.5*((sample-mean)/std).square()-math.log(std)-.5*math.log(2*math.pi)).sum(-1)

def episodic_gae(reward,value,gamma=.99,lam=.95):
 if reward.ndim!=1 or value.shape!=reward.shape or not len(reward):raise ValueError('One complete nonempty episode required')
 if not torch.isfinite(reward).all() or not torch.isfinite(value).all():raise ValueError('Nonfinite returns')
 advantage=torch.zeros_like(value);carry=value.new_zeros(());next_value=value.new_zeros(())
 for tick in range(len(reward)-1,-1,-1):
  delta=reward[tick]+gamma*next_value-value[tick]
  carry=delta+gamma*lam*carry;advantage[tick]=carry;next_value=value[tick]
 return advantage,advantage+value

@torch.no_grad()
def assemble(episodes,actor,critic,device,profile=PROFILE):
 rows=[]
 for episode in episodes:
  if not episode['complete']:raise ValueError('Partial episode cannot be used as finite terminal')
  features=episode['features'].to(device);sample=episode['sample'].to(device);old=episode['log_prob'].to(device)
  reward=episode['reward'].to(device)*profile['reward_scale'];gate=episode['gate'].to(device)
  if features.shape!=(len(reward),197) or sample.shape!=(len(reward),29) or old.shape!=reward.shape or gate.shape!=reward.shape:raise ValueError('On-policy record alignment mismatch')
  mean=actor(features);error=float((log_prob(mean,sample,profile['raw_std'])-old).abs().max())
  if error>2e-4:raise ValueError('Stored behaviour likelihood differs before updates: '+str(error))
  value=critic(features);adv,returns=episodic_gae(reward,value,profile['gamma'],profile['gae_lambda'])
  rows.append(dict(features=features,sample=sample,old_log_prob=old,old_mean=mean,value=value,advantage=adv,returns=returns,actor_mask=gate>0))
 if not rows:raise ValueError('No complete legal on-policy episodes')
 batch={k:torch.cat([r[k] for r in rows]) for k in rows[0]}
 mask=batch['actor_mask']
 if not mask.any():raise ValueError('No actually active local-control samples')
 adv=batch['advantage'][mask];batch['advantage']=(batch['advantage']-adv.mean())/adv.std(unbiased=False).clamp_min(1e-6)
 return batch

def optimize(actor,critic,anchor,actor_optimizer,critic_optimizer,batch,generator,profile=PROFILE):
 rows=[];actor_updates=critic_updates=0;stop='epoch_budget';active=batch['actor_mask'];std=profile['raw_std']
 for epoch in range(profile['epochs']):
  order=torch.randperm(len(active),generator=generator,device='cpu')
  for first in range(0,len(order),profile['minibatch']):
   indices=order[first:first+profile['minibatch']].to(active.device);x=batch['features'][indices]
   critic_optimizer.zero_grad(set_to_none=True);pred=critic(x);value_loss=.5*(pred-batch['returns'][indices]).square().mean()
   if not torch.isfinite(value_loss):raise FloatingPointError('Nonfinite value loss')
   value_loss.backward();vnorm=torch.nn.utils.clip_grad_norm_(critic.parameters(),profile['gradient_clip'])
   if not torch.isfinite(vnorm):raise FloatingPointError('Nonfinite value gradient')
   critic_optimizer.step();critic_updates+=1
   selected=indices[active[indices]];receipt=dict(epoch=epoch+1,critic_update=critic_updates,value_loss=float(value_loss.detach()),critic_gradient_norm=float(vnorm),critic_samples=len(indices),actor_samples=len(selected))
   if len(selected):
    features=batch['features'][selected];mean=actor(features);new=log_prob(mean,batch['sample'][selected],std)
    logratio=new-batch['old_log_prob'][selected];ratio=logratio.exp()
    exact_kl=.5*((mean-batch['old_mean'][selected])/std).square().sum(-1).mean()
    if not torch.isfinite(ratio).all() or not torch.isfinite(exact_kl):raise FloatingPointError('Invalid likelihood ratio')
    if float(exact_kl)>profile['target_kl']:
     receipt.update(actor_update=actor_updates,actor_step_performed=False,exact_behaviour_kl=float(exact_kl));rows.append(receipt);stop='registered_behaviour_kl_limit';break
    advantage=batch['advantage'][selected]
    policy_loss=torch.maximum(-advantage*ratio,-advantage*ratio.clamp(1-profile['clip_epsilon'],1+profile['clip_epsilon'])).mean()
    with torch.no_grad():reference=anchor(features)
    anchor_kl=.5*((mean-reference)/std).square().mean()
    actor_loss=policy_loss+profile['initial_anchor_kl_weight']*anchor_kl
    actor_optimizer.zero_grad(set_to_none=True);actor_loss.backward();norm=torch.nn.utils.clip_grad_norm_(actor.parameters(),profile['gradient_clip'])
    if not torch.isfinite(norm):raise FloatingPointError('Nonfinite actor gradient')
    actor_optimizer.step();actor_updates+=1
    receipt.update(actor_update=actor_updates,actor_step_performed=True,policy_loss=float(policy_loss.detach()),anchor_kl_mean_joint=float(anchor_kl.detach()),exact_behaviour_kl=float(exact_kl.detach()),actor_gradient_norm=float(norm),clip_fraction=float(((ratio-1).abs()>profile['clip_epsilon']).float().mean()))
   else:receipt.update(actor_update=actor_updates,actor_step_performed=False)
   rows.append(receipt)
  if stop!='epoch_budget':break
 return dict(actor_updates=actor_updates,critic_updates=critic_updates,stop=stop,steps=rows)
