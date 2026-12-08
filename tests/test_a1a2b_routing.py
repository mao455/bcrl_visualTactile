"""Reject shape-compatible wrong identities and verify joint command isolation."""
import copy
from pathlib import Path
import pytest,torch
from visuotactile.dual_methods import control_plan,require_known
from visuotactile.dual_training import load_config,load_frontend,validate_frontend_reuse
from visuotactile.visual_history_b.feedback import new_feedback
from visuotactile.position_control import project_processed_position_targets,REACHABLE_POSITION_EXECUTION


def test_a2_completed_sample_state_half_is_isolated_through_actual_output_formula():
    stats=dict(robot_mean=torch.zeros(178),robot_std=torch.ones(178),command_scale=torch.ones(29),command_offset=torch.zeros(29))
    model=new_feedback(stats,method='visual_history_a2')
    previous=torch.zeros(1,2,29);limits=torch.tensor([-2.,2.]).expand(29,2);raw=torch.zeros_like(previous)
    sample=torch.zeros(1,2,58);sample[...,:29]=.0002;sample[...,29:]=10
    base=control_plan('visual_history_a2',sample)
    first=model.compose_chain(base,raw,None,limits,previous=previous)['u_exec']
    sample[...,29:]=-100
    other=model.compose_chain(control_plan('visual_history_a2',sample),raw,None,limits,previous=previous)['u_exec']
    assert torch.equal(first,other)
    sample[...,:29]+=.0001
    changed=model.compose_chain(control_plan('visual_history_a2',sample),raw,None,limits,previous=previous)['u_exec']
    torch.testing.assert_close(changed-first,torch.full_like(first,.0001),rtol=0,atol=1e-8)


@pytest.mark.parametrize('method',['visual_history_a1','visual_history_a2','visual_history_b'])
def test_other_frontend_identity_rejected_before_tensor_loading(tmp_path,method):
    c=load_config('configs/'+method+'.json');c.pop('frontend_reuse',None)
    f=tmp_path/'wrong.pt';torch.save(dict(identity=dict(config={'method':'visual_history_a'}),ema={}),f)
    with pytest.raises(ValueError,match='identity mismatch'):load_frontend(c,f,device='cpu')


@pytest.mark.parametrize('method',['visual_history_a1','visual_history_a2','visual_history_b'])
def test_wrong_backend_identity_rejected_even_when_29d_shapes_match(tmp_path,monkeypatch,method):
    import visuotactile.dual_deployment as deployment
    import visuotactile.models.native_vision as vision
    c=load_config('configs/'+method+'.json')
    monkeypatch.setattr(deployment,'load_frontend',lambda *a,**kw:(object(),'frontend_SHA'))
    class Dino:
        def to(self,*args):return self
        def eval(self):return self
    monkeypatch.setattr(vision,'NativeDinoSpatial',Dino)
    f=tmp_path/'wrong_backend.pt';torch.save(dict(identity=dict(config={'method':'visual_history_a'},frontend_sha256='frontend_SHA'),model={}),f)
    metadata=dict(joint_limits_rad=torch.tensor([[-2.,2.]]*29)[None])
    with pytest.raises(ValueError,match='Mismatched feedback/frontend'):
        deployment.SensorController(c,metadata,backend_checkpoint=f,device='cpu')


def test_a1_reuse_rejects_wrong_semantic_config_and_sha():
    c=load_config('configs/visual_history_a1.json');wrong=copy.deepcopy(c);wrong['loss']['position']=0
    with pytest.raises(ValueError,match='semantics differ'):validate_frontend_reuse(wrong)
    wrong=copy.deepcopy(c);wrong['frontend_reuse']['frontend_sha256']='0'*64
    with pytest.raises(ValueError,match='bytes changed'):validate_frontend_reuse(wrong)


def test_nominal_cache_rejects_cross_method_identity(tmp_path,monkeypatch):
    import hashlib,json
    import visuotactile.dual_training as training
    from types import SimpleNamespace
    from visuotactile.dual_methods import ENCODING_VERSION
    from visuotactile.dual_data import sha256
    c=load_config('configs/visual_history_a2.json');c['output']=str(tmp_path)
    class Trajectory:
        entry=dict(source_sha256='source')
        def __len__(self):return 9
    key=dict(version=c['model_version'],frontend_sha256='front',source_sha256='source',horizon=12,commit=3,ddim=16,ticks=9,encoding=ENCODING_VERSION,method=c['method'],output_dim=58,statistics_sha256=sha256(c['statistics']))
    target=tmp_path/'nominal'/(hashlib.sha256(json.dumps(key,sort_keys=True).encode()).hexdigest()+'.pt');target.parent.mkdir()
    torch.save(dict(identity=dict(key,method='visual_history_b')),target)
    with pytest.raises(ValueError,match='Nominal identity mismatch'):
        training.nominal(c,Trajectory(),SimpleNamespace(output_dim=58),'front',device='cpu')


@pytest.mark.parametrize('name',['B1','a','fp','visual_history_a3','unknown'])
def test_unknown_method_is_not_implicitly_fp(name):
    with pytest.raises(ValueError,match='Unknown'):require_known(name)
    with pytest.raises(ValueError,match='Unknown'):control_plan(name,torch.zeros(1,12,29))
