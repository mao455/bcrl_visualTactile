import copy
import pytest
import torch
from visuotactile.local_feedback_adapter import PROFILE,LocalFeedbackAdapter,measured_gate,validate,install
from visuotactile.models.native_dp import TargetResidual
from test_target_residual import statistics,observations
from test_sensor_feedback import config
from visuotactile.sensor_feedback import install as install_sensor
from visuotactile.position_control import REACHABLE_POSITION_EXECUTION
from visuotactile.residual_output import REACHABLE_CENTERED_OUTPUT


def test_distance_gate_reliability_and_units():
 g=torch.zeros(6,52);g[1,38]=.07;g[2,38]=.08;g[3,50]=1.;g[4,51]=5/60;g[5,51]=4/60
 assert torch.allclose(measured_gate(g),torch.tensor([1.,.5,0.,0.,0.,1.]),atol=1e-6)
 with pytest.raises(ValueError):measured_gate(torch.zeros(4,51))
 g[0,0]=float('nan')
 with pytest.raises(ValueError):measured_gate(g)


def test_contract_cannot_silently_change_gate_or_truth():
 for key,value in [('uses_truth',True),('inner_distance_m',.07),('maximum_stale_ticks',10)]:
  bad=dict(PROFILE);bad[key]=value
  with pytest.raises(ValueError):validate(bad)


def test_zero_map_and_near_gradient():
 torch.manual_seed(1);m=LocalFeedbackAdapter();g=torch.zeros(1,3,52);g[0,2,38]=.1
 x=m(g,g,torch.randn(1,3,178),torch.randn(1,3,29),torch.randn(1,3,29))
 assert torch.equal(x,torch.zeros_like(x));(x-1).square().sum().backward()
 assert m.net[-1].weight.grad.norm()>0
 with torch.no_grad():m.net[-1].bias.fill_(1.)
 y=m(g,g,torch.randn(1,3,178),torch.randn(1,3,29),torch.randn(1,3,29))
 assert torch.equal(y[0,2],torch.zeros(29)) and torch.equal(y[0,0],torch.ones(29))


def test_frozen_parent_and_causal_exact_far_outputs(config):
 torch.set_num_threads(2);torch.manual_seed(4)
 parent=TargetResidual(statistics(),[1.]*29,execution_adapter=REACHABLE_POSITION_EXECUTION,output_contract=REACHABLE_CENTERED_OUTPUT)
 with torch.no_grad():parent.policy[-1].weight.normal_(0,.02)
 child=copy.deepcopy(parent);install_sensor(child,config);install(child,PROFILE)
 assert all(p.requires_grad==name.startswith('local_feedback_adapter.') for name,p in child.named_parameters())
 x=observations(steps=6,batch=1);g=torch.zeros(1,6,52);g[:,:3,38]=.2
 old,_=parent(x);new,_=child(dict(x,sensor_geometry=g));assert torch.equal(old,new)
 with torch.no_grad():child.local_feedback_adapter.net[-1].bias.fill_(.1)
 learned,_=child(dict(x,sensor_geometry=g));assert torch.equal(learned[:,:3],old[:,:3])
 assert not torch.equal(learned[:,3:],old[:,3:])
 changed=g.clone();changed[:,4:,38]=.5
 future,_=child(dict(x,sensor_geometry=changed));assert torch.equal(future[:,:4],learned[:,:4])
 for key,value in parent.state_dict().items():assert torch.equal(value,child.state_dict()[key])
 with pytest.raises(ValueError):install(child,PROFILE)


def test_reject_learned_geometry_or_wrong_output(config):
 parent=TargetResidual(statistics(),[1.]*29);install_sensor(parent,config)
 with pytest.raises(ValueError):install(parent,PROFILE)
 parent=TargetResidual(statistics(),[1.]*29,execution_adapter=REACHABLE_POSITION_EXECUTION,output_contract=REACHABLE_CENTERED_OUTPUT)
 install_sensor(parent,config)
 with torch.no_grad():parent.sensor_geometry.net[-1].bias[0]=1
 with pytest.raises(ValueError):install(parent,PROFILE)
