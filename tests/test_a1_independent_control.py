"""Executable A1 command-anchor and geometric-conditioning counterexamples."""
import copy
import io

import pytest
import torch

from visuotactile.execution_learning import ideal_execution_bounds
from visuotactile.position_control import project_processed_position_targets,REACHABLE_POSITION_EXECUTION
from visuotactile.visual_history_b.feedback import new_feedback


def statistics():
    return dict(robot_mean=torch.zeros(178),robot_std=torch.ones(178),
        action_scale=torch.linspace(3.,5.,29),action_offset=torch.linspace(-.5,.5,29),
        command_scale=torch.linspace(.5,1.5,29),command_offset=torch.linspace(-.2,.2,29))


def observations(steps=4,batch=2):
    g=torch.Generator().manual_seed(189)
    def rand(*shape):return torch.randn(*shape,generator=g)*.03
    cursor=torch.arange(steps).remainder(3).expand(batch,-1)
    return dict(robot=rand(batch,steps,178),visual=rand(batch,steps,512),
        plans=rand(batch,steps,12,29),plan_valid=cursor[...,None]+torch.arange(12)<12,
        plan_cursor=cursor,previous_nominal=rand(batch,steps,29),
        previous_nominal_valid=torch.ones(batch,steps,dtype=torch.bool),
        valid=torch.ones(batch,steps,dtype=torch.bool),
        tactile=dict(force_w_N=rand(batch,steps*2,5,3),force_local_N=rand(batch,steps*2,5,3),
            position_base_m=rand(batch,steps*2,5,3),
            rotation_base=torch.eye(3).expand(batch,steps*2,5,3,3).clone(),
            time_s=torch.arange(steps*2).double()[None].expand(batch,-1)/120),
        tactile_valid=torch.ones(batch,steps*2,dtype=torch.bool))


@pytest.mark.parametrize('amplitude',[0.,.25,3.,-3.])
def test_a1_command_and_correction_never_add_geometric_nominal(amplitude):
    m=new_feedback(statistics(),method='visual_history_a1')
    previous=torch.full((2,4,29),.2);limits=torch.tensor([-1.,1.]).expand(29,2)
    raw=torch.full_like(previous,amplitude)
    first=m.compose_chain(torch.full_like(previous,-100.),raw,None,limits,previous=previous)
    changed=m.compose_chain(torch.full_like(previous,100.),raw,None,limits,previous=previous)
    bounds=ideal_execution_bounds(previous,limits,REACHABLE_POSITION_EXECUTION)
    expected_pre=previous+(bounds[...,1]-bounds[...,0])*raw
    expected=project_processed_position_targets(expected_pre,previous,limits,REACHABLE_POSITION_EXECUTION)
    for field in ('u_pre','u_exec','delta'):
        assert torch.equal(first[field],changed[field])
    assert torch.equal(first['u_pre'],expected_pre)
    assert torch.equal(first['u_exec'],expected)
    torch.testing.assert_close(first['delta'],(expected_pre-previous)*m.action_scale)
    if amplitude==0:
        assert torch.equal(first['u_exec'],previous)
        assert torch.count_nonzero(first['delta'])==0
        a0=new_feedback(statistics(),method='visual_history_a')
        old=a0.compose_chain(torch.full_like(previous,-100.),raw,None,limits,previous=previous)
        assert not torch.equal(old['u_exec'],previous), 'Counterexample must reject the A0 formula'


def test_a1_plan_and_previous_plan_use_reached_affine_while_loss_uses_command():
    stats=statistics();m=new_feedback(stats,method='visual_history_a1').eval()
    inp=observations(steps=2,batch=1);captured={}
    m.intent.register_forward_pre_hook(lambda _,args:captured.update(plans=args[0].detach().clone()))
    m.feedback.register_forward_pre_hook(lambda _,args:captured.setdefault('previous',[]).append(args[0].detach().clone()))
    with torch.no_grad():m(inp)
    torch.testing.assert_close(captured['plans'],inp['plans']*stats['action_scale']+stats['action_offset'])
    previous=torch.stack([value[:,-30:-1] for value in captured['previous']],1)
    torch.testing.assert_close(previous,inp['previous_nominal']*stats['action_scale']+stats['action_offset'])
    assert torch.equal(m.action_scale,stats['command_scale'])
    assert torch.equal(m.action_offset,stats['command_offset'])
    assert torch.equal(m.plan_scale,stats['action_scale'])
    assert m.architecture()['control_anchor']=='actual pre-action actuator target p_t'


def test_a1_plan_path_has_gradient_without_direct_command_shortcut_and_masks_tail():
    torch.manual_seed(718);m=new_feedback(statistics(),method='visual_history_a1').eval()
    with torch.no_grad():m.policy[-1].weight.normal_(0.,.03)
    inp=observations(steps=2,batch=1)
    inp['plans'].requires_grad_();inp['previous_nominal'].requires_grad_()
    raw,_=m(inp);raw.square().sum().backward()
    assert inp['plans'].grad[inp['plan_valid']].abs().sum()>0
    assert torch.count_nonzero(inp['plans'].grad[~inp['plan_valid']])==0
    assert inp['previous_nominal'].grad.abs().sum()>0
    # Geometry can influence learned r; it has no residual-independent route.
    inp2=copy.deepcopy({k:v for k,v in inp.items() if k not in ('plans','previous_nominal')})
    inp2.update(plans=inp['plans'].detach()+1.,previous_nominal=inp['previous_nominal'].detach())
    with torch.no_grad():changed,_=m(inp2)
    assert (changed-raw.detach()).abs().max()>1e-6


def test_a1_strict_checkpoint_cannot_accept_a0_and_b_remains_identical():
    torch.manual_seed(321);default=new_feedback(statistics())
    torch.manual_seed(321);b=new_feedback(statistics(),method='visual_history_b')
    assert default.state_dict().keys()==b.state_dict().keys()
    assert all(torch.equal(v,b.state_dict()[k]) for k,v in default.state_dict().items())
    a1=new_feedback(statistics(),method='visual_history_a1')
    with pytest.raises(RuntimeError):a1.load_state_dict(default.state_dict(),strict=True)
    with pytest.raises(RuntimeError):b.load_state_dict(a1.state_dict(),strict=True)
    with pytest.raises(ValueError,match='Unknown'):new_feedback(statistics(),method='unknown')


def test_a1_optimizer_strict_save_restore_continues_same_update():
    torch.manual_seed(912);m=new_feedback(statistics(),method='visual_history_a1').train()
    opt=torch.optim.AdamW(m.parameters(),lr=1e-4)
    inp=observations(steps=2,batch=1);p=torch.zeros(1,2,29);limits=torch.tensor([-1.,1.]).expand(29,2)
    valid=inp['valid'];target=torch.full_like(p,.001)
    def update(model,optimizer):
        optimizer.zero_grad(set_to_none=True);raw,_=model(inp)
        chain=model.compose_chain(inp['plans'][...,0,:],raw,None,limits,previous=p)
        loss=model.objective(chain['u_exec'],target,chain['delta'],valid,
            u_pre=chain['u_pre'],execution_bounds=chain['execution_bounds'])
        loss.backward();assert model.policy[-1].weight.grad.norm()>0;optimizer.step()
        return loss.detach()
    assert torch.isfinite(update(m,opt))
    buffer=io.BytesIO();torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict()),buffer);buffer.seek(0)
    payload=torch.load(buffer,weights_only=False)
    restored=new_feedback(statistics(),method='visual_history_a1').train();restored.load_state_dict(payload['model'],strict=True)
    other=torch.optim.AdamW(restored.parameters(),lr=1e-4);other.load_state_dict(payload['optimizer'])
    torch.testing.assert_close(update(m,opt),update(restored,other),atol=0,rtol=0)
    for key,value in m.state_dict().items():
        torch.testing.assert_close(value,restored.state_dict()[key],atol=0,rtol=0)
