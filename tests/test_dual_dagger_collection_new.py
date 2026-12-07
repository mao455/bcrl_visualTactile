"""CPU provenance tests for the deferred new-method DAgger recorder."""
import json

import h5py
import numpy as np
import pytest
import torch

from visuotactile import dual_dagger_collection as dc


def trace(queue=3):
    n = 8; tick = torch.arange(n)
    return dict(source=tick.ge(2).long(), valid=tick.ge(2 if queue == 1 else 4),
        clean=tick.ge(2 if queue == 1 else 4), source_step=(tick-(queue-1)).clamp_min(0),
        queue_length=torch.full((n,), queue), takeover=torch.full((n,), 2),
        segment=torch.tensor([0, 0, 1, 1, 2, 2, 2, 2]))


@pytest.mark.parametrize('queue', [1, 3])
def test_student_and_transfer_never_supervised(queue):
    mask, segment = dc.supervision_from_trace(**trace(queue))
    assert mask.tolist() == [False]*4+[True]*4
    assert segment.tolist() == [0, 0, 1, 1, 2, 2, 2, 2]


def test_reject_future_suggestions_and_second_authority_switch():
    value = trace(); value['source_step'][5] = 7
    with pytest.raises(ValueError, match='Future'):
        dc.supervision_from_trace(**value)
    value = trace(); value['source'][6] = 0
    with pytest.raises(ValueError, match='irreversible'):
        dc.supervision_from_trace(**value)


def test_training_family_cannot_be_dev_or_validation():
    class Pool:
        manifest = {'entries': {'train': {'family': 'layout10_train_28817000'},
                                'validation': {'family': 'layout10_train_28817001'}}}
        def ids(self, split): return [split]
    p = Pool()
    assert dc.training_cases(p, ['layout10_train_28817000'])[0]['seed'] == 28817000
    for family in ['layout10_train_28817001', 'development_291202100', 'layout10_train_291203200']:
        with pytest.raises(ValueError):
            dc.training_cases(p, [family])


def capture(tmp_path):
    source = tmp_path/'data.h5'; n = 8; t = np.arange(n)/60
    identity = 'dagger01_visual_history_a_28817000'
    meta = dict(contact_bodies=dc.FINGERS, control_dt=1/60, physics_dt=1/120,
        joint_limits_rad=[[[-3., 3.]]*29], joint_order=['q'+str(i) for i in range(29)])
    u = np.arange(n, dtype=np.float32)[:, None]*np.ones((n, 29), np.float32)*.001
    previous = np.concatenate((np.zeros((1, 29), np.float32), u[:-1]))
    with h5py.File(source, 'w') as f:
        f.attrs['metadata_json'] = json.dumps(meta)
        e = f.create_group('episodes/'+identity); e.attrs.update(complete=True, length=n)
        fields = {'obs/time_s':t, 'obs/step_id':np.arange(n),
            'obs/finger_joint_position_rad':np.zeros((n, 2, 29), np.float32),
            'obs/contact_time_s':np.stack((t-1/120, t), -1),
            'obs/contact_valid':np.ones(n, bool),
            'obs/contact_substeps_local_N':np.zeros((n, 2, 5, 3), np.float32),
            'obs/contact_substeps_w_N':np.zeros((n, 2, 5, 3), np.float32),
            'obs/finger_position_base_m':np.zeros((n, 2, 5, 3), np.float32),
            'obs/finger_rotation_base':np.zeros((n, 2, 5, 3, 3), np.float32),
            'obs/actuator_target_rad':previous,
            'obs/proprio':np.zeros((n, 58), np.float32),
            'obs/camera_time_s':np.broadcast_to(t[:, None], (n, 3)),
            'obs/camera_valid':np.ones((n, 3), bool),
            'transition/target_after_rad':u, 'transition/position_requested_rad':u,
            'transition/position_applied_rad':u,
            'transition/actuator_substep_target_rad':np.broadcast_to(u[:, None], (n, 2, 29)),
            'transition/diagnostics_after/joint_position_rad':np.zeros((n, 29), np.float32),
            'transition/dagger/expert_mapped_target_rad':u,
            'frames/rgb_u8':np.zeros((n, 3, 3, 2, 2), np.uint8),
            'frames/depth_m':np.zeros((n, 3, 1, 2, 2), np.float32),
            'frames/depth_valid':np.ones((n, 3, 1, 2, 2), bool)}
        names = dict(source='control_source', valid='expert_label_valid', clean='switch_clean',
            source_step='expert_source_step', queue_length='expert_queue_length', takeover='takeover_tick', segment='segment_id')
        fields.update({'transition/dagger/'+names[k]:v.numpy() for k,v in trace().items()})
        for key, value in fields.items(): e.create_dataset(key, data=value)
    return source, identity


def test_full_prefix_actual_targets_and_backend178_rebuild(tmp_path):
    source, episode = capture(tmp_path)
    record, _ = dc.record_from_capture(source, episode)
    assert record['robot'].shape == (8, 178)
    assert record['supervision_mask'].tolist() == [False]*4+[True]*4
    assert torch.equal(record['robot'][:, 58:87][1:], record['u_expert'][:-1])
    # The past request/actual slots are strictly from the preceding real tick.
    assert torch.equal(record['robot'][1:, 116:145], record['u_expert'][:-1])
    with h5py.File(source, 'r+') as f:
        f['episodes'][episode]['transition/actuator_substep_target_rad'][6, 1, 0] += .01
    with pytest.raises(ValueError, match='PD targets'):
        dc.record_from_capture(source, episode)


def test_independent_manifest_loads_without_modifying_original(tmp_path, monkeypatch):
    from visuotactile import dual_data
    source, episode = capture(tmp_path)
    monkeypatch.setattr(dc, 'ROOT', tmp_path)
    monkeypatch.setattr(dual_data, 'ROOT', tmp_path)
    root = tmp_path/'data'/'dagger01'; root.mkdir(parents=True)
    original = tmp_path/'original.json'; original.write_text('{"immutable": true}')
    old_hash = dc.sha256(original)
    plan = dict(data_root='data/dagger01', original_manifest='original.json', original_manifest_sha256=old_hash,
        methods={'visual_history_a':{'frontend_sha256':'abc'}})
    row = dict(accepted_for_training=True, source=str(source), source_sha256=dc.sha256(source),
        identity=episode, family='layout10_train_28817000')
    manifest = dc.publish_method_manifest(plan, 'visual_history_a', [row])
    pool = dual_data.Pool(manifest)
    assert pool.ids('train') == [episode] and pool.ids('validation') == []
    assert len(pool.trajectory(episode)) == 8
    assert dc.sha256(original) == old_hash
    assert dc.publish_method_manifest(plan, 'visual_history_a', [row]) == manifest


def test_incomplete_native_episode_never_admitted(tmp_path):
    source, episode = capture(tmp_path)
    with h5py.File(source, 'r+') as f:
        f['episodes'][episode].attrs['complete'] = False
    with pytest.raises(ValueError, match='Incomplete'):
        dc.record_from_capture(source, episode)


def test_gate_rejects_original_unfinished_program_before_any_collection(monkeypatch):
    class Pool:
        manifest_path = 'original'
    gate = dict(version=dc.GATE_VERSION, round_index=1, original_manifest_sha256='hash',
        methods={method:{'config':method} for method in dc.METHODS})
    def read(p):
        if p == 'gate': return gate
        if p in dc.METHODS:
            return dict(method=p, formal=True, epochs=60,backend_epochs=60, output='outputs/test')
        return dict(epoch=599, remaining_updates=1)
    monkeypatch.setattr(dc, 'read', read)
    monkeypatch.setattr(dc, 'research_configuration', lambda *args:{'selection_rule':[]})
    gate['research_sha256']='hash'
    monkeypatch.setattr(dc, 'Pool', lambda *args:Pool())
    monkeypatch.setattr(dc, 'sha256', lambda p:'hash')
    with pytest.raises(ValueError, match='unfinished'):
        dc.verify_completion_gate('gate')


def test_resume_interrupted_opportunity_is_unknown_not_retried(tmp_path,monkeypatch):
    from visuotactile import dual_data
    monkeypatch.setattr(dc,'ROOT',tmp_path); monkeypatch.setattr(dual_data,'ROOT',tmp_path)
    spec=dict(family='layout10_train_28817000',seed=28817000,event_seed=28917000,split='train')
    method='visual_history_a'; identity='dagger01_'+method+'_28817000'
    directory=tmp_path/'outputs'/'round1'/method/identity; directory.mkdir(parents=True)
    plan=dict(output='outputs/round1',data_root='data/round1')
    result=dc.resumed_case(plan,method,spec)
    assert result['technical_unknown'] and result['legal'] is None
    assert not result['accepted_for_training'] and not result['replacement_attempt']
    assert dc.resumed_case(plan,method,spec)==result


def test_fingerprint_ignores_policy_identity_but_keeps_real_sensors(tmp_path):
    source,episode=capture(tmp_path); record,_=dc.record_from_capture(source,episode)
    original=dc.training_fingerprint(source,episode,record)
    with h5py.File(source,'r+') as f:
        f.attrs['collector_policy_sha256']='different'
    assert dc.training_fingerprint(source,episode,record)==original
    with h5py.File(source,'r+') as f:
        f['episodes'][episode]['frames/depth_m'][4,0,0,0,0]+=.001
    assert dc.training_fingerprint(source,episode,record)!=original


def test_same_development_selection_rule_and_final_tie():
    def result(success,held):
        return {'episodes':[dict(cohort='development',legal=True,strict_success=success,held12=held),
                            dict(cohort='train',legal=True,strict_success=True)]}
    assert dc.selection_key(result(True,False),30)>dc.selection_key(result(False,True),60)
    assert dc.selection_key(result(True,True),30)>dc.selection_key(result(True,True),60)


def test_shared_pool_is_union_deduplicated_and_preserves_original(tmp_path,monkeypatch):
    import shutil
    from visuotactile import dual_data
    monkeypatch.setattr(dc,'ROOT',tmp_path);monkeypatch.setattr(dual_data,'ROOT',tmp_path)
    raw=tmp_path/'data'/'raw'; raw.mkdir(parents=True)
    source,episode=capture(raw);record,_=dc.record_from_capture(source,episode)
    old='original_training'; validation='original_validation'
    observations=tmp_path/'data'/'old_observations.pt'
    records={old:record,validation:record};torch.save(records,observations)
    def entry(family):
        return dict(path=dc.relative(source),episode=episode,family=family,
                    source_sha256=dc.sha256(source),supervision_mask=record['supervision_mask'].tolist(),
                    control_segment=record['control_segment'].tolist())
    original=tmp_path/'data'/'original.json'
    dc.atomic_json(original,dict(version=dc.DATA_VERSION,observations=dc.relative(observations),
        observations_sha256=dc.sha256(observations),splits=dict(train=[old],validation=[validation]),
        entries={old:entry('layout10_train_28817001'),validation:entry('layout10_validation_1')}))
    original_hash=dc.sha256(original);original_pool=dual_data.Pool(original)
    output=tmp_path/'outputs'/'round1';output.mkdir(parents=True)
    case=dict(family='layout10_train_28817000',seed=28817000,event_seed=28917000,split='train')
    plan=dict(version=dc.VERSION,round_index=1,gate='unused',original_manifest=dc.relative(original),
        original_manifest_sha256=original_hash,cases=[case],output=dc.relative(output),data_root='data/round1')
    dc.atomic_json(output/'plan.json',plan)
    for method in dc.METHODS:
        directory=output/method;directory.mkdir()
        row=dict(case,accepted_for_training=True,legal=True,strict_success=True,
            source=dc.relative(source),source_sha256=dc.sha256(source),identity=episode,method=method)
        dc.atomic_json(directory/'result.json',dict(version=dc.VERSION,software_complete=True,
            method=method,rows=[row]))
    monkeypatch.setattr(dc,'verify_completion_gate',lambda gate:({},original_pool))
    target='data/shared/manifest.json'
    assert dc.aggregate_shared(dc.relative(output),target)==target
    combined=dual_data.Pool(target)
    assert combined.ids('train')==[old,episode]
    assert combined.ids('validation')==[validation]
    assert len(combined.manifest['dagger_provenance'][episode])==2
    assert len(combined.manifest['duplicates'])==1
    assert dc.sha256(original)==original_hash
    for field in records[old]:
        assert torch.equal(records[old][field],combined.records[old][field])
    assert dc.aggregate_shared(dc.relative(output),target)==target


def test_expanded_stage_requires_all_pairs_and_matching_weights(monkeypatch):
    settings=dict(train_seeds=[1,2,3,4],development_seeds=list(range(32)),evaluation_lanes=2)
    specs=[dict(cohort=g,seed=s,event_seed=s+100000) for g,seeds in
        [('train',settings['train_seeds']),('development',settings['development_seeds'])] for s in seeds]
    configuration=dict(method='visual_history_a')
    row=dict(config='config',frontend='front',frontend_sha256='front-hash',backend='back',
             backend_sha256='back-hash',evaluation='evaluation',evaluation_sha256='evaluation-hash')
    evaluation=dict(version='tight_dual_complete_native_v1',software_complete=True,
        complete_native_episodes=True,method='visual_history_a',frontend_only=False,
        registration=dict(specifications=specs,num_envs=2,frontend_sha256='front-hash',backend_sha256='back-hash'),
        episodes=[dict(r,software_complete=True) for r in specs])
    monkeypatch.setattr(dc,'read',lambda p:evaluation if p=='evaluation' else configuration)
    monkeypatch.setattr(dc,'sha256',lambda p:p+'-hash')
    monkeypatch.setattr(dc,'_checkpoint',lambda p:dict(epoch=60 if p=='front' else 30,
        identity=dict(config=configuration,stage='frontend' if p=='front' else 'backend',frontend_sha256='front-hash')))
    assert dc._verify_stage('visual_history_a',row,30,settings)==evaluation
    evaluation['episodes'].pop()
    with pytest.raises(ValueError,match='registered paired'):
        dc._verify_stage('visual_history_a',row,30,settings)


def test_legacy_fp_gate_is_explicitly_rejected(monkeypatch):
    monkeypatch.setattr(dc,'read',lambda p:dict(version='tight_dual_dagger_ready_v1',round_index=1,
        methods={'implicitrdp_fp':{},'visual_history_b':{}}))
    with pytest.raises(ValueError,match='matched A/B'):
        dc.verify_completion_gate('unused')
