import copy
import inspect
import numpy as np
import pytest
import torch
from visuotactile.models.native_dp import TargetResidual,load_residual
from visuotactile.native_data import residual_batch
from visuotactile.sensor_feedback import GeometryEmbedding,OnlineGeometry,install,profile
from test_target_residual import statistics,observations,segment

ROOT='outputs/visuotactile/run/ab_next_stage_20261203_01/sensor_geometry_cache_v1'


def test_zero_initialization_preserves_complete_old_policy_and_new_branch_learns():
    torch.set_num_threads(2);torch.manual_seed(42)
    parent=TargetResidual(statistics(),[1.]*29).eval()
    with torch.no_grad():parent.policy[-1].weight.normal_(0,.02)
    child=copy.deepcopy(parent);install(child,profile(ROOT))
    inputs=observations(steps=5,batch=1)
    extended=dict(inputs,sensor_geometry=torch.randn(1,5,52))
    expected,_=parent(inputs);actual,_=child(extended)
    assert torch.equal(expected,actual)
    for key,value in parent.state_dict().items():assert torch.equal(value,child.state_dict()[key])
    optimizer=torch.optim.AdamW(child.parameters(),lr=1e-4)
    (actual-.2).square().mean().backward()
    assert child.sensor_geometry.net[-1].weight.grad.norm()>0
    optimizer.step()
    learned,_=child(extended);changed=copy.deepcopy(extended);changed['sensor_geometry']+=.2
    altered,_=child(changed)
    assert (learned-altered).abs().max()>1e-7
    old_payload=dict(updates=1,residual_version=parent.version,model=parent.state_dict(),configuration={})
    restored=load_residual(old_payload)
    assert torch.equal(restored(inputs)[0],expected)


def test_full_sequence_matches_causal_ticks_and_rejects_missing_input():
    torch.set_num_threads(2);torch.manual_seed(43)
    model=TargetResidual(statistics(),[1.]*29).eval();install(model,profile(ROOT))
    with torch.no_grad():
        model.policy[-1].weight.normal_(0,.02);model.sensor_geometry.net[-1].weight.normal_(0,.02)
    inputs=observations(steps=8,batch=1);inputs['sensor_geometry']=torch.randn(1,8,52)
    with torch.no_grad():
        full,_=model(inputs);state=None;out=[]
        for t in range(8):
            x,state=model(segment(inputs,t,t+1),state);out.append(x)
        changed=copy.deepcopy(inputs);changed['sensor_geometry'][:,5:]+=1
        future,_=model(changed)
    torch.testing.assert_close(full,torch.cat(out,1),atol=2e-6,rtol=2e-5)
    torch.testing.assert_close(full[:,:5],future[:,:5],atol=1e-7,rtol=1e-6)
    assert (full[:,5:]-future[:,5:]).abs().max()>1e-6
    with pytest.raises(ValueError):model({k:v for k,v in inputs.items() if k!='sensor_geometry'})
    assert set(inspect.signature(OnlineGeometry.observe).parameters)=={'self','image','depth_valid','proprio','actuator_target_rad','episode_id','step_id'}


def test_loader_requires_real_training_and_strict_sensor_state():
    model=TargetResidual(statistics(),[1.]*29);config=profile(ROOT);install(model,config)
    payload=dict(updates=1,residual_version=model.version,model=model.state_dict(),configuration=dict(sensor_geometry=config,
        sensor_geometry_initialization=dict(requires_training_before_deployment=True)))
    loaded=load_residual(payload)
    assert loaded.input_keys==model.input_keys
    for key,value in model.state_dict().items():assert torch.equal(value,loaded.state_dict()[key])
    broken=copy.deepcopy(payload);broken['updates']=0
    with pytest.raises(ValueError):load_residual(broken)
    broken=copy.deepcopy(payload);del broken['model']['sensor_geometry.net.0.weight']
    with pytest.raises(RuntimeError):load_residual(broken)


def test_batch_padding_does_not_copy_future_geometry():
    inputs=observations(steps=4,batch=1)
    record={k:({name:value[0] for name,value in v.items()} if k=='tactile' else v[0]) for k,v in inputs.items() if k!='valid'}
    record['sensor_geometry']=torch.arange(4*52).reshape(4,52).float()
    out=residual_batch([record],2,6,'cpu')
    assert torch.equal(out['sensor_geometry'][0,:2],record['sensor_geometry'][2:])
    assert out['sensor_geometry'][0,2:].eq(0).all() and out['valid'].tolist()==[[True,True,False,False]]
