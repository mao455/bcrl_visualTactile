import copy
import torch
import pytest
from visuotactile.dual_temporal import action_windows,overlap_weights,history_indices
from visuotactile.dual_data import latest_force


def record(n=24):
    return dict(time=torch.arange(n)/60,u=torch.arange(n)[:,None].repeat(1,29).float(),
                supervision_mask=torch.ones(n,dtype=torch.bool),control_segment=torch.zeros(n,dtype=torch.long))


def test_exact_time_and_takeover():
    r=record();r['supervision_mask'][:5]=False;r['control_segment'][5:]=2
    r['supervision_mask'][15:17]=False;r['control_segment'][17:]=4
    _,m,idx=action_windows(r,[5,14,17,23],12)
    assert idx[0].tolist()==list(range(5,17))
    assert m.sum(1).tolist()==[10,1,7,1]
    with pytest.raises(ValueError):action_windows(r,[4],12)
    index,valid=history_indices(torch.tensor([0,6,12]),[-12,-6,0],24)
    assert valid.tolist()==[[False,False,True],[False,True,True],[True,True,True]]
    assert index[2].tolist()==[0,6,12]


def test_overlap_mass_and_last_slot():
    r=record();r['supervision_mask'][:7]=False
    a,w,c=overlap_weights(r,12);_,m,i=action_windows(r,a,12)
    mass=torch.zeros(24);mass.scatter_add_(0,i[m],w[m])
    assert torch.allclose(mass[r['supervision_mask']],torch.ones(17))
    assert not mass[:7].any()
    assert len(a)==17 and c[-1]==12 and c[7]==1


def test_force_latest_missing_and_no_future():
    local=torch.arange(3*2*15).reshape(3,2,5,3).float()
    stamps=torch.tensor([[0.,.01],[.02,.03],[.04,.05]])
    f,v=latest_force(local,stamps,torch.tensor([True,True,False]),torch.tensor([.005,.03,.1]))
    assert torch.equal(f[0],local[0,0].flatten())
    assert torch.equal(f[1],local[1,1].flatten())
    assert not v[2].any() and not f[2].any()
    local[0,1]+=999
    assert torch.equal(f,latest_force(local,stamps,torch.tensor([True,True,False]),torch.tensor([.005,.03,.1]))[0])


@pytest.fixture(scope='module')
def bmodel():
    from visuotactile.visual_history_b import VisualHistoryPolicy
    torch.manual_seed(123)
    return VisualHistoryPolicy().eval()


def frames(n):
    return dict(patches=torch.randn(n,3,384,18,32),depth=torch.randn(n,3,2,18,32),
                time=(torch.arange(n,dtype=torch.float64)/60)[:,None].expand(-1,3),
                valid=torch.ones(n,3,dtype=torch.bool))


def test_b_independent_reads_and_proprio(bmodel):
    f=frames(13);r=dict(robot=torch.randn(13,178),time=torch.arange(13,dtype=torch.float64)/60)
    with torch.no_grad():c,back,m=bmodel.encode(r,f)
    assert c.shape==(13,512) and back.shape==(13,512) and len(m.frames)==13
    changed=copy.deepcopy(m);changed.current=m.current.clone()
    # Nonselected time4 cannot enter explicit readout; recurrent memory deliberately held fixed.
    changed.frames[4]=(4,m.frames[4][1]+100,m.frames[4][2],m.frames[4][3])
    with torch.no_grad():assert torch.equal(bmodel.readout(m,r['time'][-1]),bmodel.readout(changed,r['time'][-1]))
    changed.frames[0]=(0,m.frames[0][1]+1,m.frames[0][2],m.frames[0][3])
    with torch.no_grad():assert not torch.allclose(bmodel.readout(m,r['time'][-1]),bmodel.readout(changed,r['time'][-1]))
    r2={**r,'robot':r['robot'].clone()};r2['robot'][:,87:]+=100
    with torch.no_grad():c2,_,_=bmodel.encode(r2,f)
    assert torch.equal(c,c2)


def test_b_lanes_reset_and_missing_rows(bmodel):
    from visuotactile.visual_history_b.model import LaneHistory
    f=frames(4);r=torch.randn(4,178);time=torch.arange(4,dtype=torch.float64)/60
    lanes=LaneHistory(bmodel);single=None
    with torch.no_grad():
        for tick in range(4):
            frame={k:v[tick] for k,v in f.items()}
            single=bmodel.observe(r[tick],time[tick],tick,frame,single)
            active=[10,11] if tick<2 else [10]
            n=len(active)
            out=lanes.observe(active,r[tick:tick+1].expand(n,-1),time[tick:tick+1].expand(n),[tick]*n,
                              {k:v[None].expand(n,*v.shape) for k,v in frame.items()})
            assert torch.equal(out[0],bmodel.condition(single,time[tick])[0])
        keep=lanes.memories[10];lanes.reset(11)
        assert lanes.memories[10] is keep
        frame={k:v[:1] for k,v in f.items()};frame['valid']=torch.zeros_like(frame['valid'])
        out=lanes.observe([11],r[:1],time[:1],[0],frame)
        assert torch.isfinite(out).all()
        with pytest.raises(ValueError):lanes.observe([11],r[:1],time[:1],[2],frame)


def test_b_explicit_gradient(bmodel):
    f=frames(13);r=dict(robot=torch.randn(13,178),time=torch.arange(13,dtype=torch.float64)/60)
    with torch.no_grad():_,_,m=bmodel.encode(r,f)
    for j,frame in enumerate(m.frames):m.frames[j]=(frame[0],frame[1].detach().requires_grad_(),frame[2],frame[3])
    bmodel.readout(m,r['time'][-1]).square().sum().backward()
    for j,frame in enumerate(m.frames):
        if j in (0,6,12):assert frame[1].grad is not None and frame[1].grad.abs().sum()>0
        else:assert frame[1].grad is None


def test_fp_full_prefix_causality():
    from visuotactile.implicitrdp_fp import ForcePredictionPolicy
    torch.manual_seed(29)
    model=ForcePredictionPolicy().eval()
    b=dict(force=torch.randn(1,16,15),force_valid=torch.ones(1,16,15,dtype=torch.bool),
           slow_q=torch.randn(1,2,29),slow_force=torch.randn(1,2,15),
           slow_force_valid=torch.ones(1,2,15,dtype=torch.bool),slow_valid=torch.ones(1,2,dtype=torch.bool))
    slow=(torch.randn(1,298,768),torch.ones(1,298,dtype=torch.bool));noise=torch.randn(1,16,44)
    short=copy.deepcopy(b);short['force'][:,7:]=0;short['force_valid'][:,7:]=False
    future=copy.deepcopy(b);future['force'][:,7:]+=1000
    with torch.no_grad():
        a=model(noise,10,b,slow);p=model(noise,10,short,slow);f=model(noise,10,future,slow)
        altered=noise.clone();altered[:,7:]+=100
        n=model(altered,10,b,slow)
        assert torch.allclose(a[:,:7],p[:,:7],atol=2e-6,rtol=0)
        assert torch.equal(a[:,:7],f[:,:7]) and torch.equal(a[:,:7],n[:,:7])
        # Complete causal token computation agrees with an actually shorter prefix.
        normalized=model.normalize_inputs(b);temporal=model.temporal(normalized['force'],normalized['force_valid'])
        prefix=model.denoiser(noise[:,:7],10,cond=slow[0],temporal_cond=temporal[:,:7],
             memory_padding_mask=torch.zeros(1,306,dtype=torch.bool))
        assert torch.allclose(a[:,:7],prefix,atol=2e-6,rtol=0)
        pa=model.predict(b,noise,slow);pp=model.predict(short,noise,slow)
        assert torch.allclose(pa[:,:7],pp[:,:7],atol=1e-5,rtol=0)


def test_fp_letterbox_no_crop():
    from visuotactile.implicitrdp_fp.model import letterbox
    rgb=torch.full((1,3,252,448),255,dtype=torch.uint8);out=letterbox(rgb)
    assert out.shape==(1,3,224,224)
    assert not out[:,:,:49].any() and not out[:,:,175:].any()
    assert torch.allclose(out[:,:,49:175],torch.ones(1,3,126,224))


def test_measured_encoder_avoids_normalization_roundtrip_and_future():
    from visuotactile.dual_data import measured_q
    packet=dict(finger_joint_position_rad=torch.stack((torch.arange(29),torch.arange(29)+1)).float(),
        contact_time_s=torch.tensor([0.,.01]),time_s=torch.tensor(.005))
    assert torch.equal(measured_q(packet),torch.arange(29).float())
    packet['time_s']=torch.tensor(.01)
    assert torch.equal(measured_q(packet),torch.arange(29).float()+1)


def test_legacy_a_geometry_rng_advances_and_restores():
    from types import SimpleNamespace
    from visuotactile.anchor_continue import geometry_selection
    obj=SimpleNamespace(horizon=24,loss_context={'x':dict(stage=torch.zeros(100,dtype=torch.long),contact_mask=torch.zeros(100,5,dtype=torch.bool))})
    selected=[('x',t) for t in range(0,80,6)]
    torch.manual_seed(8091);first,_=geometry_selection(obj,selected,{'x':100});state=torch.get_rng_state()
    second,_=geometry_selection(obj,selected,{'x':100});torch.set_rng_state(state)
    resumed,_=geometry_selection(obj,selected,{'x':100})
    assert torch.equal(second,resumed) and not torch.equal(first,second)


def test_fp_slot_zero_takeover_tail():
    r=record(20);r['supervision_mask'][:5]=False;r['control_segment'][5:]=2
    _,m,ix=action_windows(r,[5,19],16,offset=-1)
    assert ix[0,0]==4 and not m[0,0] and m[0,1:].all()
    assert m[1].tolist()==[True,True]+[False]*14
    r=record(3);_,m,ix=action_windows(r,[0],16,offset=-1)
    assert ix[0,0]==-1 and m[0].tolist()==[False,True,True,True]+[False]*12


def test_common_training_stride_is_independent_of_commit():
    from visuotactile.anchor_sampling import training_anchors,planning_anchors
    r=record(21);r['supervision_mask'][:5]=False
    assert training_anchors(r).tolist()==list(range(5,21))
    assert planning_anchors(r,commit=3).tolist()==list(range(6,21,3))
    assert planning_anchors(r,commit=6).tolist()==[6,12,18]


@pytest.mark.parametrize('method',['implicitrdp_fp','visual_history_b'])
def test_compilation_preserves_state_and_shape(method):
    # Isolate compiler CUDA discovery from legacy CPU-only preflight tests.
    import subprocess,sys
    code="""
import torch
from visuotactile.dual_training import compile_denoiser
if METHOD=='visual_history_b':
    from visuotactile.visual_history_b import VisualHistoryPolicy
    m=VisualHistoryPolicy().eval();x=torch.randn(1,12,29);kw=dict(global_cond=torch.randn(1,512))
else:
    from visuotactile.implicitrdp_fp import ForcePredictionPolicy
    m=ForcePredictionPolicy().eval();x=torch.randn(1,16,44)
    kw=dict(cond=torch.randn(1,298,768),temporal_cond=torch.randn(1,16,768),memory_padding_mask=torch.zeros(1,315,dtype=torch.bool))
tick=torch.tensor([7]);keys=set(m.state_dict())
with torch.no_grad():expected=m.denoiser(x,tick,**kw)
compile_denoiser(m,'eager')
with torch.no_grad():actual=m.denoiser(x,tick,**kw)
assert torch.equal(expected,actual) and set(m.state_dict())==keys
""".replace('METHOD',repr(method))
    subprocess.run([sys.executable,'-c',code],check=True)
