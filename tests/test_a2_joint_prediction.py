"""A2 semantics are established by real 58D layers and isolated x0 gradients."""
import pytest
import torch
from visuotactile.dual_temporal import masked_group_mse
from visuotactile.visual_history_a2 import VisualHistoryPolicy,joint_labels,split_prediction


@pytest.fixture(scope='module')
def model():
    torch.manual_seed(2026111401)
    return VisualHistoryPolicy(dict(command_scale=torch.linspace(1.,2.,29),command_offset=torch.linspace(-1.,0.,29),
        reached_scale=torch.linspace(3.,4.,29),reached_offset=torch.linspace(.1,.4,29)))


class GeometryProbe:
    def __init__(self):self.seen=None
    def loss(self,prediction,truth,valid,scale,offset,context):
        self.seen=(prediction,truth,scale,offset)
        value=(((prediction-offset)/scale-truth).square()*valid[...,None]).sum()/valid.sum().clamp_min(1)
        return value,dict(position=float(value.detach()),rotation=0.,hand_geometry=0.)


def test_58d_order_and_independent_physical_affines(model):
    command=torch.arange(2*12*29).reshape(2,12,29).float()/100
    reached=-command-10
    joined=joint_labels(command,reached)
    y,z=split_prediction(joined)
    assert torch.equal(y,command) and torch.equal(z,reached)
    normalized=joined*model.action_scale+model.action_offset
    torch.testing.assert_close(normalized[...,:29],command*model.command_scale+model.command_offset)
    torch.testing.assert_close(normalized[...,29:],reached*model.reached_scale+model.reached_offset)
    assert model.denoiser.down_modules[0][0].blocks[0].block[0].in_channels==58
    assert model.denoiser.final_conv[-1].out_channels==58
    assert tuple(model.denoiser.down_modules[0][0].blocks[0].block[0].weight.shape[:2])==(256,58)
    assert len(model.denoiser.mid_modules)==2


def test_fixed_joint_sample_state_half_never_becomes_command(model):
    x=torch.randn(2,12,58)
    y=model.command_prediction(x).clone()
    x[...,29:]+=100
    assert torch.equal(model.command_prediction(x),y)
    x[...,:29]+=.01
    torch.testing.assert_close(model.command_prediction(x),y+.01)
    # This audit isolates a completed x0 sample. Joint denoising is permitted
    # to couple both halves through the common U-Net during sampling.


def test_joint_terms_equal_two_arm_hand_losses_and_geometry_state_only(model):
    target=joint_labels(torch.randn(2,12,29),torch.randn(2,12,29))
    valid=torch.ones(2,12,dtype=torch.bool);valid[0,5:]=False;valid[1,9:]=False
    weights=torch.linspace(.1,1.,24).reshape(2,12)
    prediction=torch.randn(2,12,58,requires_grad=True);probe=GeometryProbe()
    actual=model.x0_loss(prediction,target,valid,weight=weights,geometry=dict(objective=probe))
    command,reached=split_prediction(prediction);y,z=split_prediction(target)
    lu=masked_group_mse(command,y*model.command_scale+model.command_offset,valid,weights)
    lq=masked_group_mse(reached,z*model.reached_scale+model.reached_offset,valid,weights)
    geometry=(((reached-model.reached_offset)/model.reached_scale-z).square()*valid[...,None]).sum()/valid.sum()
    torch.testing.assert_close(actual,lu+lq+geometry)
    assert probe.seen[0].shape[-1]==29 and torch.equal(probe.seen[1],z)
    direct=[]
    for loss in (lu,lq,geometry):direct.append(torch.autograd.grad(loss,prediction,retain_graph=True)[0])
    assert torch.count_nonzero(direct[0][...,29:])==0
    assert torch.count_nonzero(direct[1][...,:29])==0
    assert torch.count_nonzero(direct[2][...,:29])==0
    for gradient in direct:
        assert torch.count_nonzero(gradient[~valid])==0
        assert torch.count_nonzero(gradient[valid])>0


def test_both_halves_are_noised_and_never_passed_as_clean_conditions(model,monkeypatch):
    captured={}
    class Capture(torch.nn.Module):
        def forward(self,x,t,global_cond):
            captured.update(x=x,t=t,condition=global_cond)
            return x
    monkeypatch.setattr(model,'denoiser',Capture())
    condition=torch.randn(2,512);target=joint_labels(torch.ones(2,12,29),-torch.ones(2,12,29))
    valid=torch.ones(2,12,dtype=torch.bool);probe=GeometryProbe()
    loss=model.loss(condition,target,valid,generator=torch.Generator().manual_seed(19),geometry=dict(objective=probe))
    clean=target*model.action_scale+model.action_offset
    assert captured['condition'] is condition and captured['condition'].shape==(2,512)
    assert not torch.equal(captured['x'][...,:29],clean[...,:29])
    assert not torch.equal(captured['x'][...,29:],clean[...,29:])
    assert torch.isfinite(loss)


def test_real_unet_forward_backward_and_sampling_shapes(model):
    model.zero_grad(set_to_none=True)
    condition=torch.randn(1,512,requires_grad=True);target=torch.randn(1,12,58)
    valid=torch.ones(1,12,dtype=torch.bool);valid[:,-2:]=False
    loss=model.loss(condition,target,valid,generator=torch.Generator().manual_seed(11),geometry=dict(objective=GeometryProbe()))
    loss.backward()
    gradient=model.denoiser.final_conv[-1].weight.grad
    assert torch.isfinite(loss) and torch.isfinite(gradient).all()
    assert gradient[:29].norm()>0 and gradient[29:].norm()>0 and condition.grad.norm()>0
    sample=model.predict(condition.detach(),torch.randn(1,12,58))
    assert sample.shape==(1,12,58) and torch.isfinite(sample).all()
    assert not torch.equal(*split_prediction(sample))
    model.zero_grad(set_to_none=True)


def test_strict_restore_rejects_29d_or_mismatched_affines(model):
    state=model.state_dict();wrong=dict(state)
    wrong['action_scale']=wrong['action_scale'][:29]
    with pytest.raises(RuntimeError,match='size mismatch'):model.load_state_dict(wrong,strict=True)
    # Failed load may copy matching entries but must never silently pad a head.
    model.load_state_dict(state,strict=True)
    with pytest.raises(ValueError,match='independent'):VisualHistoryPolicy(dict(action_scale=torch.ones(29)))
    stats={k:getattr(model,k).clone() for k in ('command_scale','command_offset','reached_scale','reached_offset')}
    stats['action_scale']=torch.ones(58)
    with pytest.raises(ValueError,match='joint affine'):VisualHistoryPolicy(stats)


def test_real_contact_source_keeps_y_z_distinct(model):
    from visuotactile.dual_data import Pool
    pool=Pool();tr=pool.trajectory(pool.ids('train')[0]);d=tr.data
    contact=d['supervision_mask']&(d['force'].reshape(len(tr),5,3).norm(dim=-1)>.1).any(-1)
    tick=int(contact.nonzero()[0]);joined=joint_labels(d['u'][tick:tick+1],d['q_reached'][tick:tick+1])
    y,z=split_prediction(joined)
    assert not torch.equal(y,z)
    assert torch.equal(y,d['u'][tick:tick+1]) and torch.equal(z,d['q_reached'][tick:tick+1])


def test_actual_reached_geometry_and_microbatch_reduction(model):
    from visuotactile.dual_data import Pool
    from visuotactile.dual_temporal import action_windows,overlap_weights
    from visuotactile.visual_history_a.objective import ReachedObjective,slice_context
    pool=Pool();tr=pool.trajectory(pool.ids('train')[0]);objective=ReachedObjective(tr.metadata)
    anchors,weights,_=overlap_weights(tr.data,12)
    context=objective.visit(tr,anchors,weights,seed=19,epoch=0,visit=0)
    start=int(context['selected'][:,0].nonzero()[0]);stop=start+4
    y,valid,index=action_windows(tr.data,anchors[start:stop],12)
    z=tr.data['q_reached'][index.clamp_max(len(tr)-1)]
    target=joint_labels(y,z);prediction=(target*model.action_scale+model.action_offset+.001).requires_grad_()
    selected=slice_context(context,start,stop);mass=(selected['weight']*valid).sum()
    full=model.x0_loss(prediction,target,valid,weight=selected['weight'],geometry=selected)
    gradient=torch.autograd.grad(full,prediction,retain_graph=True)[0]
    auxiliary,_=objective.loss(prediction[...,29:],z,valid,model.reached_scale,model.reached_offset,selected)
    auxiliary_gradient=torch.autograd.grad(auxiliary,prediction)[0]
    assert auxiliary>0 and auxiliary_gradient[...,29:].norm()>0
    assert auxiliary_gradient[...,:29].count_nonzero()==0
    total=prediction.sum()*0.
    for tick in range(len(target)):
        sub=slice_context(selected,tick,tick+1)
        value=model.x0_loss(prediction[tick:tick+1],target[tick:tick+1],valid[tick:tick+1],weight=sub['weight'],geometry=sub)
        total=total+value*(sub['weight']*valid[tick:tick+1]).sum()/mass
    micro_gradient=torch.autograd.grad(total,prediction)[0]
    torch.testing.assert_close(total,full,rtol=2e-5,atol=1e-8)
    torch.testing.assert_close(micro_gradient,gradient,rtol=2e-5,atol=1e-8)


@pytest.mark.parametrize('width',[29,44,57,59])
def test_joint_split_rejects_wrong_model_outputs(width):
    with pytest.raises(ValueError,match='ordered'):split_prediction(torch.zeros(1,12,width))
