"""Causality, independent supervision clocks, absolute blocks and schedule."""
import math
import numpy as np
import torch
from visuotactile.vitac_data import causal_window, targets
from third_party.vitacformer.aggregation import make_aggregator
from third_party.vitacformer.scheduler import _get_cosine_schedule_with_warmup_lr_lambda

def learning_rate_factor(step,total):
    return _get_cosine_schedule_with_warmup_lr_lambda(step,num_warmup_steps=1000,num_training_steps=total,num_cycles=.5)


def record(n=125):
    t=np.arange(n,dtype=np.float64)/60
    return dict(time=t,q=np.ones((n,29),np.float32)*.3,u=np.ones((n,29),np.float32)*.7,
                legal=np.ones(n,bool),segment=np.zeros(n,np.int64),
                force_time=np.arange(n*2,dtype=np.float64)/120-1/120,
                force=np.arange(n*2*15,dtype=np.float32).reshape(-1,15),force_valid=np.ones(n*2,bool))


def test_observation_window_never_uses_future():
    r=record();a=70
    x=causal_window(r['time'],r['q'],r['force_time'],r['force'],r['force_valid'],r['time'][a])
    altered=record();altered['q'][a+1:]=999;altered['force'][2*a+2:]=999
    y=causal_window(altered['time'],altered['q'],altered['force_time'],altered['force'],altered['force_valid'],r['time'][a])
    np.testing.assert_array_equal(x['qpos'],y['qpos']);np.testing.assert_array_equal(x['tactile'],y['tactile'])
    assert x['qpos'].shape==(6,29) and x['tactile'].shape==(18,30)
    np.testing.assert_array_equal(x['tactile'][:,15:],x['tactile'][:,:15]-x['tactile'][:1,:15])


def test_force_and_action_masks_use_their_own_clocks():
    r=record();x=targets(r,100)
    assert x['action_valid'].sum()==25
    assert x['future_valid'].sum()==13
    np.testing.assert_allclose(x['actions'][0]+r['q'][100],r['u'][100])
    r['legal'][110:]=False;r['segment'][110:]=-1
    y=targets(r,100)
    assert y['action_valid'].sum()==10 and y['future_valid'].sum()==5
    assert not y['actions'][~y['action_valid']].any()


def test_author_cold_start_ramp_and_reset():
    agg=make_aggregator()
    ramp=torch.arange(100,dtype=torch.float32)[:,None].repeat(1,29)*.001
    first=agg.action_aggregate({'action':ramp[None]})
    assert abs(first['action'][0][0]-.0465607)<1e-7
    assert first['action/raw'][0][0]==0
    for tick in range(6,103,6):
        out=agg.action_aggregate({'action':(ramp+tick*.001)[None]})
        if tick>=96:np.testing.assert_allclose(out['action'][0],tick*.001,atol=1e-7)
    fresh=make_aggregator()
    np.testing.assert_array_equal(fresh.action_aggregate({'action':ramp[None]})['action'],first['action'])


def test_public_schedule_boundaries():
    assert learning_rate_factor(0,28560)==0
    assert learning_rate_factor(500,28560)==.5
    assert learning_rate_factor(1000,28560)==1
    assert abs(learning_rate_factor(14780,28560)-.5)<1e-14
    assert learning_rate_factor(28560,28560)==0


def test_diagnostic_scene_query_cannot_override_selected_live_mesh_gate(monkeypatch,tmp_path):
    import json
    from types import SimpleNamespace
    from visuotactile import live_collision, state_benchmark
    env=SimpleNamespace(cfg=SimpleNamespace(sim=SimpleNamespace(enable_scene_query_support=True)))
    def query_failure(_):raise RuntimeError('self-hit positive control unavailable')
    monkeypatch.setattr(state_benchmark,'collision_evidence',query_failure)
    for legal in (True,False):
        gate=dict(legal=legal,version='live_collision_mesh_bounds_v1')
        monkeypatch.setattr(live_collision,'clearance',lambda _:gate)
        assert state_benchmark.initial_collision_evidence(env,dict(collision_gate='live_collision_mesh_bounds_v1'),tmp_path)==gate
        assert json.loads((tmp_path/'scene_query_diagnostic.json').read_text())['available'] is False
    import pytest
    with pytest.raises(RuntimeError,match='self-hit'):
        state_benchmark.initial_collision_evidence(env,{},tmp_path)
    def mesh_failure(_):raise RuntimeError('authoritative mesh unavailable')
    monkeypatch.setattr(live_collision,'clearance',mesh_failure)
    with pytest.raises(RuntimeError,match='authoritative'):
        state_benchmark.initial_collision_evidence(env,dict(collision_gate='live_collision_mesh_bounds_v1'),tmp_path)


def test_positive_control_retains_first_technical_error_and_stops_after_success(monkeypatch,tmp_path):
    import json
    from visuotactile import vitac_evaluation
    failed=tmp_path/'expert_positive_native';failed.mkdir()
    (failed/'first_error.txt').write_text('pre-action query error')
    launched=[]
    def launch(command,out,*args):
        launched.append(out)
        result=out/'expert_positive';result.mkdir()
        (result/'result.json').write_text(json.dumps(dict(software_complete=True,success=True)))
    monkeypatch.setattr(vitac_evaluation,'launch',launch)
    cfg=dict(max_technical_attempts=3,execution_backend={'physics_device':'cuda:0'},limits={})
    vitac_evaluation.positive_control(tmp_path,{},cfg,{'seed':123})
    vitac_evaluation.positive_control(tmp_path,{},cfg,{'seed':123})
    assert len(launched)==1 and launched[0].name=='expert_positive_native_attempt02'
    assert (failed/'first_error.txt').read_text()=='pre-action query error'


def test_three_policy_comparison_excludes_rejected_and_unknown_pairs(tmp_path,monkeypatch):
    import json
    from visuotactile import vitac_report
    specs=[dict(family=f'f{i}',seed=i) for i in range(3)]
    (tmp_path/'evaluation_registration.json').write_text(json.dumps(dict(families=specs,configuration={'roles':['first','last','B']})))
    stage=tmp_path/'final32';stage.mkdir()
    for i in range(3):
        attempt=stage/f'family{i:02d}_attempt01';attempt.mkdir()
        for role in ['first','last','B']:
            if i==2 and role=='B':continue
            directory=attempt/f'{role}_{i}';directory.mkdir()
            result=dict(software_complete=True,legal=not(i==1 and role=='first'),success=(i==0 and role=='last'),reasons={})
            (directory/'result.json').write_text(json.dumps(result))
    monkeypatch.setattr(vitac_report,'episode_metrics',lambda _:dict(geometry_observed=True))
    rows,summary=vitac_report.collect(tmp_path)
    assert len(rows)==9
    assert summary['policies']['first']['raw_denominator']==3
    assert summary['policies']['first']['collision_rejected']==1
    assert summary['policies']['B']['technical_incomplete']==1
    assert summary['paired']['first-last']['n']==2
    assert summary['paired']['first-B']['n']==1
    assert summary['paired']['last-B']['n']==2
    assert summary['paired']['first-last']['losses']==1


def test_batch_repair_counts_previous_attempts_per_opportunity(tmp_path,monkeypatch):
    import json
    from collections import Counter
    from visuotactile import vitac_evaluation as task
    def save(p,value):
        p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value))
    owner=tmp_path/'owner'
    save(owner/'session.json',dict(resource_root=str(owner),expert_sha256='expert',visual_arithmetic={}))
    cfg=dict(stage='development',resource_root=str(owner),max_technical_attempts=3,max_physical_lanes=2,
        roles=['first','last','B'],template_batch={},execution_backend={},limits={},
        baseline=dict(frontend='front',backend='back',frontend_sha256='h',backend_sha256='h',execution_adapter={}))
    save(tmp_path/'configuration.json',cfg)
    save(tmp_path/'evaluation_registration.json',dict(development=[dict(seed=0,family='f')]))
    for role in ['first','last']:save(tmp_path/role/'training/complete.json',{})
    prior=tmp_path/'development/family00_attempt01'
    save(prior/'plan.json',dict(cases=[dict(name=f'{r}_0',role=r) for r in ['first','last','B']]))
    monkeypatch.setattr(task,'sources',lambda:{})
    monkeypatch.setattr(task,'sha256',lambda _:'h')
    launched=[]
    def launch(command,out,*args):
        plan=json.loads((out/'plan.json').read_text());roles=[c['role'] for c in plan['cases']]
        launched.append(roles)
        for case in plan['cases']:
            if case['role']=='last':continue
            save(out/case['name']/'result.json',dict(software_complete=True,legal=case['role']!='B',success=False))
    monkeypatch.setattr(task,'launch',launch)
    task.run(tmp_path,tmp_path/'configuration.json')
    counts=Counter(['first','last','B'])
    counts.update(r for batch in launched for r in batch)
    assert counts==dict(first=2,last=3,B=2)
    assert all(len(batch)<=2 for batch in launched)
    assert json.loads((tmp_path/'development/complete.json').read_text())['opportunities']==2
    number=len(launched)
    task.run(tmp_path,tmp_path/'configuration.json')
    assert len(launched)==number  # No physical result or exhausted unknown is replayed.
