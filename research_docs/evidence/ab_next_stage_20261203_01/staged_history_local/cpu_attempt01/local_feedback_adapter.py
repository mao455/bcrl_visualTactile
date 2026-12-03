"""Learn a local sensor correction while preserving the inherited full controller.

The gate is computed from measured RGB-D/FK condition fields, never native
success, privileged stage, or an expert. A zero gate preserves inherited raw
outputs and recurrent state exactly on the same causal observation history.
"""
import copy
import torch
from torch import nn

PROFILE = dict(version='sensor_local_feedback_adapter_v1',inner_distance_m=.06,
 outer_distance_m=.08,maximum_stale_ticks=4,hidden_width=256,
 inputs='normalized_geometry52,normalized_robot_first87,current_nominal29,parent_raw29',
 output='29 additive raw corrections in the inherited reachable-centered map',
 trainable_scope='local_feedback_adapter only; inherited controller and zero geometry embedding frozen',
 geometry_fusion='zero frozen feedback embedding; direct adapter only',
 uses_expert=False,uses_truth=False)


CENTER_PROFILE=dict(PROFILE,version="sensor_center_distance_local_feedback_adapter_v1",
 gate_distance="norm(mean of four symmetric observed object-minus-goal keypoint vectors); translation only")

HISTORY_PROFILE=dict(CENTER_PROFILE,version='sensor_center_history_local_feedback_adapter_v1',
 history_lags=[1,6,12],history='Normalized actually observed geometry at preceding native ticks, plus one presence flag per lag; episode reset only',
 inputs='current197 plus causal3x(geometry52,presence1)',history_parameters='none; fixed buffers only')

def validate(value):
 if value not in (PROFILE,CENTER_PROFILE,HISTORY_PROFILE):raise ValueError('Unknown local feedback adapter profile')
 return copy.deepcopy(value)


def measured_gate(geometry,profile=None):
 profile=PROFILE if profile is None else validate(profile)
 if geometry.shape[-1]!=52 or not torch.isfinite(geometry).all():
  raise ValueError('Expected finite observed geometry52')
 error=geometry[...,38:50].reshape(*geometry.shape[:-1],4,3)
 distance=(error.mean(-2).norm(dim=-1) if profile in (CENTER_PROFILE,HISTORY_PROFILE) else error.norm(dim=-1).amax(-1))
 gate=((profile['outer_distance_m']-distance)/(profile['outer_distance_m']-profile['inner_distance_m'])).clamp(0.,1.)
 reliable=(geometry[...,50]<.5)&(geometry[...,51]<=profile['maximum_stale_ticks']/60.+1e-7)
 return torch.where(reliable,gate,0.)


class LocalFeedbackAdapter(nn.Module):
 def __init__(self,profile=None):
  super().__init__();self.profile=validate(PROFILE if profile is None else profile)
  self.net=nn.Sequential(nn.Linear(197,256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),nn.Linear(256,29))
  nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)

 def forward(self,geometry,normalized_geometry,normalized_robot,nominal,parent_raw,history_context=None):
  if normalized_robot.shape[-1]!=178 or parent_raw.shape[-1]!=29 or nominal.shape!=parent_raw.shape:
   raise ValueError('Local feedback input alignment differs')
  value=torch.cat((normalized_geometry,normalized_robot[...,:87],nominal,parent_raw.detach()),-1)
  if self.profile==HISTORY_PROFILE:
   if history_context is None or history_context.shape!=(*value.shape[:-1],159):raise ValueError('Actual causal geometry history required')
   value=torch.cat([value,history_context],-1)
  elif history_context is not None:raise ValueError('Unexpected history for current-only adapter')
  return self.net(value)*measured_gate(geometry,self.profile)[...,None]


def install(model,profile):
 profile=validate(profile)
 from .residual_output import REACHABLE_CENTERED_OUTPUT
 if model.output_contract!=REACHABLE_CENTERED_OUTPUT:raise ValueError('Local adapter requires the inherited reachable-centered output')
 if hasattr(model,'local_feedback_adapter') or not hasattr(model,'sensor_geometry'):
  raise ValueError('Local adapter requires one explicit zero sensor embedding')
 final=model.sensor_geometry.net[-1]
 if torch.count_nonzero(final.weight) or torch.count_nonzero(final.bias):
  raise ValueError('Local adapter cannot alter or inherit a learned feedback embedding')
 model.requires_grad_(False)
 model.local_feedback_adapter=LocalFeedbackAdapter(profile).to(model.action_scale.device)
 model.local_feedback_adapter_profile=profile
 return model
