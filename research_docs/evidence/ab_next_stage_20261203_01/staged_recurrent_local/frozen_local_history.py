"""Explicit training-only reuse of causally advanced, entirely frozen recurrent state."""
import copy
import torch
PROFILE=dict(version='frozen_local_recurrent_state_reuse_v1',scope='training_only',
 recurrent_parameters='all_frozen',trainable_parameters='local_feedback_adapter_only',
 history='advance every actual observation once per episode group, detach at existing32tick boundaries',
 optimizer='unchanged128-supervised-tick windows, complete shuffled episode groups',
 deployment_changed=False)

def configure(request,model,configuration):
 if request is None:return False
 if request!=PROFILE:raise ValueError('Unknown frozen-state reuse contract')
 from .local_feedback_adapter import validate
 validate(getattr(model,'local_feedback_adapter_profile',None))
 if getattr(model,'local_feedback_adapter_profile',{}).get('recurrent_hidden') is not None:raise ValueError('Learned local recurrent state requires current-parameter prefix replay; frozen-state reuse is invalid')
 if not getattr(model,'history_contract',None) or not hasattr(model,'sensor_geometry'):raise ValueError('Explicit frozen-core local architecture required')
 if any(p.requires_grad!=n.startswith('local_feedback_adapter.') for n,p in model.named_parameters()):raise ValueError('Recurrent or original readout parameters are trainable')
 if torch.count_nonzero(model.sensor_geometry.net[-1].weight) or torch.count_nonzero(model.sensor_geometry.net[-1].bias):raise ValueError('Expected zero frozen geometry embedding')
 if any(isinstance(m,torch.nn.Dropout) and m.p!=0 for m in model.modules()):raise ValueError('Stochastic recurrent history cannot be reused')
 configuration['frozen_local_history_reuse']=copy.deepcopy(request)
 return True
