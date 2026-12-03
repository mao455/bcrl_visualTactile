import copy
import pytest
import torch
from visuotactile.models.native_dp import NativePolicy,TargetResidual
from visuotactile.horizon12 import profile,initialize_frontend,transfer_backend_state,validate_trained_backend
from visuotactile.position_control import continuous_image_contract
from visuotactile.inference_planning import matched_cadence,validate_matched_cadence
from visuotactile.native_data import remaining_target_plan
from test_target_residual import statistics,observations,segment


def test_real_unet_uses12_noise_slots_and_backward():
    torch.set_num_threads(2)
    model=NativePolicy('I-HistoryDP',12,modality='G00')
    model.contract=continuous_image_contract('q_reached',12)
    calls=[]
    handle=model.denoiser.register_forward_pre_hook(lambda m,a:calls.append(tuple(a[0].shape)))
    x=torch.randn(2,12,29);condition=torch.randn(2,512)
    pred=model.denoiser(x,torch.tensor([5,6]),global_cond=condition)
    assert pred.shape==(2,12,29)
    pred.square().mean().backward()
    assert torch.isfinite(model.denoiser.final_conv[-1].weight.grad).all()
    with torch.no_grad():plan=model.predict(condition,torch.Generator().manual_seed(82))
    assert plan.shape==(2,12,29) and len(calls)==17
    assert all(shape==(2,12,29) for shape in calls)
    handle.remove()


def test_h12_memory45_preserves_tick_causality_and_tail_mask():
    torch.set_num_threads(2)
    model=TargetResidual(statistics(),[.1]*29,horizon=12).eval()
    with torch.no_grad():model.policy[-1].weight.normal_(0,.02)
    inputs=observations(steps=15,batch=1)
    inputs['plans']=inputs['plans'][:,:,:12].clone()
    inputs['plan_valid']=(torch.arange(12)[None,None]+inputs['plan_cursor'][...,None])<12
    sizes=[];h=model.transformer.register_forward_pre_hook(lambda m,a:sizes.append(a[1].shape[1]))
    with torch.no_grad():
        full,_=model(inputs);state=None;parts=[]
        for t in range(15):
            pred,state=model(segment(inputs,t,t+1),state);parts.append(pred)
        changed=copy.deepcopy(inputs);changed['plans'][~inputs['plan_valid']]=999
        padded,_=model(changed)
    torch.testing.assert_close(full,torch.cat(parts,1),atol=2e-6,rtol=2e-5)
    torch.testing.assert_close(full,padded,atol=1e-7,rtol=1e-6)
    assert set(sizes)=={45} and model.architecture()['plan_tokens']==12
    for cursor in (0,3,6,11):
        plan=torch.arange(12)[None,:,None].expand(1,12,29).float()
        remaining,mask=remaining_target_plan(plan,cursor)
        assert mask.sum()==12-cursor
        assert torch.equal(remaining[0,mask,0],torch.arange(cursor,12).float())
    h.remove()


def test_explicit_contract_and_no_untrained_deployment():
    old=continuous_image_contract('u_expert');new=continuous_image_contract('u_expert',12)
    assert old['version']==6 and old['horizon']==24 and 'prediction_window' not in old
    for k in (3,6):assert validate_matched_cadence(matched_cadence(new,k),new)['horizon']==12
    with pytest.raises(ValueError):validate_trained_backend(dict(updates=0,configuration={}))
    parent=TargetResidual(statistics(),[.1]*29);child=TargetResidual(statistics(),[.1]*29,horizon=12)
    source=dict(contract=old,model=parent.state_dict())
    transferred=transfer_backend_state(child,source,source['model'],profile())
    child.load_state_dict(transferred,strict=True)
    assert torch.equal(child.plan_position.weight,parent.plan_position.weight[:12])
    assert all(torch.equal(v,parent.state_dict()[k]) for k,v in child.state_dict().items() if k!='plan_position.weight')
