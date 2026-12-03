"""New cache cadence must preserve labels and survive deployment binding."""
import copy
from types import SimpleNamespace

import pytest
import torch

from visuotactile import native_data
from visuotactile.inference_planning import (
    matched_cadence, validate_matched_cadence, backend_planning_profile)
from visuotactile.native_controller import ResidualController, InferenceTimings
from test_residual_cache_planning import Base, cache_fixture


CONTRACT = dict(horizon=24, commit=12, native_hz=60, physics_hz=120,
                inference_steps=16, visual_stride=1)


@pytest.mark.parametrize('stride', [3,6])
def test_old_offline_batch_profile_rejects_new_cadence(tmp_path, monkeypatch, stride):
    from visuotactile.offline_planning import profile
    row,binding,entry,lease=cache_fixture(tmp_path,monkeypatch)
    base=Base('q_reached');base.contract.update(CONTRACT)
    with pytest.raises(ValueError,match='K12 only'):
        native_data.cache_residual_episode(base,row,entry,lease,cache_identity=binding,
            transfer_mode='episode',scheduler_index_mode='host',
            planning_cadence=matched_cadence(CONTRACT,stride),offline_planning_profile=profile(8))
    assert not base.calls


@pytest.mark.parametrize('stride', [3, 6, 12])
@pytest.mark.parametrize('supervision', ['q_reached', 'u_expert'])
def test_matched_cache_tick_episode_parity_and_mask(tmp_path, monkeypatch, stride, supervision):
    row, binding, entry, lease = cache_fixture(tmp_path, monkeypatch, supervision)
    cadence = matched_cadence(CONTRACT, stride)
    results = []
    for mode in ['tick', 'episode']:
        base = Base(supervision)
        base.contract.update(CONTRACT)
        result = native_data.cache_residual_episode(base, row, entry, lease,
            transfer_mode=mode, scheduler_index_mode='host', cache_identity=binding,
            planning_cadence=cadence)
        assert len([c for c in base.calls if c[0] == 'observe']) == 47
        assert sum(c[1] for c in base.calls if c[0] == 'predict') == (47+stride-1)//stride
        assert torch.equal(result['plan_cursor'], torch.arange(47)%stride)
        assert torch.equal(result['plan_valid'], torch.arange(24)[None]+result['plan_cursor'][:,None]<24)
        assert torch.equal(result['base'], result['plans'][:,0])
        assert torch.equal(result['previous_nominal'][1:], result['base'][:-1])
        assert torch.equal(result['target'], row['expert_command'])
        assert torch.equal(result['supervision_mask'], row['supervision_mask'])
        assert torch.equal(result['control_segment'], row['control_segment'])
        assert result['planning_cadence'] == cadence
        results.append(result)
    for key in ['plans','plan_valid','base','visual','robot','target','previous_nominal']:
        assert torch.equal(results[0][key], results[1][key]), key


@pytest.mark.parametrize('field,value', [('frontend_commit',6),('sampler_seed',1),
    ('horizon',12),('inference_steps',8),('planning_stride',True)])
def test_malformed_cadence_rejected(field, value):
    cadence = matched_cadence(CONTRACT, 6)
    cadence[field] = value
    with pytest.raises(ValueError): validate_matched_cadence(cadence, CONTRACT)


def test_deployment_and_metrics_report_actual_cache_cadence():
    cadence = matched_cadence(CONTRACT, 6)
    payload = dict(contract=copy.deepcopy(CONTRACT),configuration=dict(planning_cadence=cadence))
    actual = backend_planning_profile(payload, 6)
    assert actual['training_cache_stride'] == 6 and actual['frontend_commit'] == 12
    for stride in [3,12]:
        with pytest.raises(ValueError): backend_planning_profile(payload, stride)
    controller = object.__new__(ResidualController)
    controller.inference_planning = actual
    controller.base = SimpleNamespace(inference_metrics=lambda:dict(rows=[],pending_cuda_events=0,
        inference_planning={'training_cache_stride':12}))
    controller.timings = InferenceTimings('cpu')
    assert controller.inference_metrics()['inference_planning'] == actual
    assert payload['contract'] == CONTRACT


def test_mismatched_cache_index_rejected_before_weight_reads(tmp_path):
    import json
    from visuotactile.anchor_continue import residual_setup
    from visuotactile.models.native_dp import TargetResidual
    root=tmp_path/'A'
    (root/'state_data').mkdir(parents=True)
    (root/'nominal').mkdir()
    for name, value in {
        'session.json': {'base_contracts':{'A':CONTRACT}},
        'configuration.json': {'residual_pair':{'version':TargetResidual.version,
            'planning_cadence':matched_cadence(CONTRACT,6)}},
        'state_data/data.json': {'splits':{'train':[],'validation':[]}},
        'nominal/index.json': {'planning_cadence':matched_cadence(CONTRACT,12)},
    }.items(): (root/name).write_text(json.dumps(value))
    with pytest.raises(ValueError,match='cadence differ'): residual_setup(root)
