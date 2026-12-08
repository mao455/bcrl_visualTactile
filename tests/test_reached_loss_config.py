"""Configured A coefficients must control loss/gradients without changing defaults."""
import json
import pytest
import torch
from visuotactile.dual_data import Pool,path
from visuotactile.dual_temporal import overlap_weights,action_windows
from visuotactile.visual_history_a.objective import ReachedObjective,DEFAULT_LOSS,slice_context


@pytest.fixture(scope='module')
def source():
    pool=Pool();return pool.trajectory(pool.ids('train')[0])


def evaluate(obj,tr):
    a,w,_=overlap_weights(tr.data,12)
    context=obj.visit(tr,a,w,seed=19,epoch=0,visit=0)
    i=int(context['selected'][:,0].nonzero()[0]);v=slice_context(context,i,i+1)
    _,valid,ix=action_windows(tr.data,a[i:i+1],12)
    truth=tr.data['q_reached'][ix.clamp_max(len(tr)-1)]
    x=(truth+.001).clone().requires_grad_()
    value,parts=obj.loss(x,truth,valid,torch.ones(29),torch.zeros(29),v)
    grad=torch.autograd.grad(value,x)[0]
    return value.detach(),grad,parts


def test_default_loss_config_exact_parity_and_scaled_gradient(source):
    configured=json.loads(path('configs/visual_history_a.json').read_text())['loss']
    assert configured==DEFAULT_LOSS
    old=evaluate(ReachedObjective(source.metadata),source)
    new=evaluate(ReachedObjective(source.metadata,configured),source)
    torch.testing.assert_close(old[0],new[0],rtol=0,atol=0)
    torch.testing.assert_close(old[1],new[1],rtol=0,atol=0)
    doubled=dict(configured,**{k:2*configured[k] for k in ('position','rotation','hand_geometry')})
    twice=evaluate(ReachedObjective(source.metadata,doubled),source)
    torch.testing.assert_close(twice[0],new[0]*2,rtol=0,atol=0)
    torch.testing.assert_close(twice[1],new[1]*2,rtol=0,atol=0)


def test_zero_coefficients_disable_auxiliary_gradients(source):
    obj=ReachedObjective(source.metadata,dict(position=0.,rotation=0.,hand_geometry=0.))
    value,grad,_=evaluate(obj,source)
    assert value==0 and torch.count_nonzero(grad)==0
    def forbidden(*args,**kwargs):raise AssertionError('Disabled hand geometry was evaluated')
    obj.original.hand_geometry=type('Disabled',(),dict(per_configuration=staticmethod(forbidden)))()
    obj.config.update(position=1.,rotation=1.)
    value,grad,parts=evaluate(obj,source)
    assert value>0 and torch.count_nonzero(grad)>0 and parts['hand_geometry']==0


@pytest.mark.parametrize('config',[dict(geometry_commit=0),dict(geometry_commit=13),dict(geometry_commit=3.5),dict(hand_geometry=-1.),dict(rotation=float('nan')),dict(sampling='typo'),dict(typo=1)])
def test_invalid_loss_config_fails_before_assets(config):
    with pytest.raises(ValueError):ReachedObjective({},config)


def test_geometry_commit_config_controls_valid_fk_slots(source):
    obj=ReachedObjective(source.metadata,dict(geometry_commit=2,hand_geometry=0.))
    a,w,_=overlap_weights(source.data,12);ctx=obj.visit(source,a,w,seed=3,epoch=0,visit=0)
    assert ctx['fk_weight'][:,:2].sum()>0 and not ctx['fk_weight'][:,2:].any()
