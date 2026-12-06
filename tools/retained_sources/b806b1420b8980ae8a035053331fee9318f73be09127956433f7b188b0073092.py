"""Staged collection-only Gaussian exploration around the existing local MLP.

The production deterministic controller is untouched. Reward is read only in
observe_execution, after the command was computed and physically acknowledged.
"""
import torch

def controller_class(base,episode_sink,generator,profile,core):
 class OnlineLocalController(base):
  def __init__(self,*args,**kwargs):
   super().__init__(*args,**kwargs)
   from visuotactile.local_feedback_adapter import PROFILE,CENTER_PROFILE
   contract=getattr(self.residual,'local_feedback_adapter_profile',None)
   if contract not in (PROFILE,CENTER_PROFILE):raise ValueError('Only existing current197 local heads are admitted')
   if contract['uses_truth'] or contract['uses_expert']:raise ValueError('No expert or privileged actor inputs')
   self.online_pending=None

  @torch.no_grad()
  def act(self,packet,diagnostics=None):
   if self.online_pending is not None:raise ValueError('Prior physical execution has not been acknowledged')
   inputs=self.prepare_feedback(packet,diagnostics)
   tick=int(packet['step_id'][0]);episode=int(packet['episode_id'][0])
   from visuotactile.local_feedback_adapter import measured_gate
   gate=measured_gate(inputs['sensor_geometry'],self.residual.local_feedback_adapter_profile)
   if gate.shape!=(1,1) or not inputs['valid'].all():raise ValueError('One real current observation required')
   captured={}
   def sample_local(module,args,mean):
    features=args[0]
    if captured or features.shape!=(1,1,197) or mean.shape!=(1,1,29):raise ValueError('One current local actor call required')
    noise=torch.randn(mean.shape,device=mean.device,dtype=mean.dtype,generator=generator)
    sample=mean+profile['raw_std']*noise*(gate>0)[...,None]
    logp=core.log_prob(mean,sample,profile['raw_std'])
    captured.update(features=features.detach().cpu()[0,0].clone(),sample=sample.detach().cpu()[0,0].clone(),
      mean=mean.detach().cpu()[0,0].clone(),log_prob=logp.detach().cpu()[0,0].clone(),gate=gate.detach().cpu()[0,0].clone())
    return sample
   measured=self.timings.begin('residual_forward_compose',tick)
   handle=self.residual.local_feedback_adapter.net.register_forward_hook(sample_local)
   try:raw,state=self.residual(inputs,self.state)
   finally:handle.remove()
   expected=captured['features'][-29:]+captured['sample']*captured['gate']
   if not torch.equal(raw.detach().cpu()[0,0],expected):raise ValueError('Exploration was not applied only in the local raw correction')
   command=self.finish_feedback(inputs,raw,state);self.timings.finish(measured)
   if not torch.isfinite(command).all():raise FloatingPointError('Nonfinite sampled command')
   self.online_pending=dict(captured,tick=tick,episode_id=episode,requested=command.detach().cpu()[0].clone())
   return command

  def observe_execution(self,transition):
   if self.online_pending is None:raise ValueError('Execution without a recorded policy action')
   pending=self.online_pending
   if int(transition['step_id'][0])!=pending['tick'] or int(transition['episode_id'][0])!=pending['episode_id']:raise ValueError('Action/reward transition identity differs')
   actual=transition['target_after_rad'].detach().cpu()[0]
   requested=transition['position_requested_rad'].detach().cpu()[0]
   if not torch.equal(requested,pending['requested']) or not torch.allclose(actual,requested,atol=1e-6,rtol=0):raise ValueError('Native actuator differed from bounded submitted target')
   reward=transition['reward'].detach().cpu()[0].clone()
   if not torch.isfinite(reward):raise FloatingPointError('Nonfinite actual native reward')
   super().observe_execution(transition)
   episode_sink.append(dict(pending,reward=reward,actual_target=actual.clone()))
   self.online_pending=None
 return OnlineLocalController
