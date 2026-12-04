"""Prepare fresh shared-command backends, bound to their current full-frame DP.

This prepares a concrete stage. It does not choose the next research experiment.
"""
import argparse
import copy
import json
import subprocess
import time
from pathlib import Path

from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.fresh_contracts import (FRESH_DATA_CONTRACT, FRESH_AGGREGATE_CONTRACT,
    FRESH_PAIRED_AGGREGATE_CONTRACT, FRESH_SENSOR_TEACHER_AGGREGATE_CONTRACT, FRESH_SENSOR_TAKEOVER_AGGREGATE_CONTRACT, residual_normalization)


def read(path):
    return json.loads(Path(path).read_text())


def prepare(root, role, epochs, *, continue_rear=False, fresh_recovery_weighting=None,
            output_contract=None, continuation_head_reset=None, offline_anchor_batch=None,
            frozen_visual_io=None, paired_group_deck=None, planning_stride=None):
    import torch
    from visuotactile.position_control import REACHABLE_POSITION_EXECUTION
    from visuotactile.execution_learning import SPAN_PROJECTION_FY_LOSS
    from visuotactile.residual_output import (REACHABLE_CENTERED_OUTPUT,REACHABLE_PREVIOUS_TARGET_OUTPUT,
        validate_output_contract,validate_head_reset)
    from visuotactile.residual_tick_window import TICK_WINDOW_CONTRACT
    from visuotactile.models.native_dp import TargetResidual, CURRENT_WEIGHT_RESIDUAL_HISTORY_VERSION
    from visuotactile.fresh_recovery import fresh_recovery_weighting_config
    from visuotactile.frozen_visual_io import validate_profile as validate_visual_io
    frozen_visual_io=validate_visual_io(frozen_visual_io)
    fresh_recovery_weighting=fresh_recovery_weighting_config(fresh_recovery_weighting)
    cache_planning=None
    if offline_anchor_batch is not None:
        from visuotactile.offline_planning import profile
        cache_planning=profile(offline_anchor_batch)
    output_contract=validate_output_contract(REACHABLE_CENTERED_OUTPUT if output_contract is None else output_contract)
    continuation_head_reset=validate_head_reset(continuation_head_reset)
    if continuation_head_reset is not None and not continue_rear:
        raise ValueError('Common head reset requires explicit backend continuation')
    if output_contract==REACHABLE_PREVIOUS_TARGET_OUTPUT and (not continue_rear or continuation_head_reset is None):
        raise ValueError('Previous-target comparison requires explicit common head reset and continuation')
    if epochs < 1:
        raise ValueError('Positive shared training exposure required')
    root = root.resolve()
    source = root / role
    destination = source / 'backend'
    if destination.exists():
        raise FileExistsError('Preserve existing backend; use explicit continuation identity')
    data = read(source / 'state_data/data.json')
    command_data = read(root / 'B/state_data/data.json')
    from visuotactile.paired_training_decks import validate_pool_pair, validate_deck
    validate_pool_pair(data, command_data, role=role, enabled=paired_group_deck is not None)
    if paired_group_deck is not None:
        if epochs != paired_group_deck.get('epochs'):
            raise ValueError('Paired rear epoch count differs from registered complete decks')
        paired_group_deck=validate_deck(paired_group_deck,data,
            data_sha256=sha256(source/'state_data/data.json'),role=role)
    front = source / 'training/best.pt'
    saved = torch.load(front, map_location='cpu', weights_only=False)
    if (saved['updates'] < 1 or saved['contract'].get('visual_stride') != 1
            or saved['contract'].get('supervision') != ('q_reached' if role == 'A' else 'u_expert')):
        raise ValueError('Expected trained fresh role-specific full-frame frontend')
    if saved['configuration']['statistics_sha256'] != sha256(source / 'state_data/statistics.pt'):
        raise ValueError('Selected frontend normalizer differs')
    stats = root / 'B/state_data/statistics.pt'
    identity=(FRESH_PAIRED_AGGREGATE_CONTRACT if paired_group_deck is not None else
        FRESH_SENSOR_TAKEOVER_AGGREGATE_CONTRACT if data.get('aggregation',{}).get('version')=='sensor_teacher_takeover_aggregate_v1' else
        FRESH_SENSOR_TEACHER_AGGREGATE_CONTRACT if data.get('aggregation',{}).get('version')=='sensor_teacher_full_aggregate_v1' else
        FRESH_AGGREGATE_CONTRACT if data.get('aggregation') else FRESH_DATA_CONTRACT)
    v = dict(version=TargetResidual.version, fresh_data_contract=identity,
        groups=[role], source_root=str(source), bases={role: dict(group='G00', modality='G00',
            checkpoint=str(front), sha256=sha256(front))},
        residual_statistics_path=str(stats), residual_statistics_sha256=sha256(stats),
        initialization_seed=2026111404, fixed_residual_scales=[1.] * 29,
        execution_adapter=REACHABLE_POSITION_EXECUTION, loss_contract=SPAN_PROJECTION_FY_LOSS,
        history_contract=dict(version=CURRENT_WEIGHT_RESIDUAL_HISTORY_VERSION),
        output_contract=output_contract, tick_window_contract=TICK_WINDOW_CONTRACT,
        learning_rate=1e-4, weight_decay=1e-4, microbatch=4, fresh_validation_count_metadata=True,
        maximum_control_tick_epochs=epochs, minimum_control_tick_epochs=epochs,
        validation_epoch_interval=1, comparison_control_tick_epochs=[epochs],
        cache_transfer_mode='episode', cache_scheduler_index_mode='host',
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        source_sha256={str(p): sha256(p) for folder in ['visuotactile', 'tools']
            for p in sorted(Path(folder).rglob('*.py'))})
    if saved['contract'].get('horizon',24)==12:
        from visuotactile.horizon12 import profile as horizon_profile
        if planning_stride is None: raise ValueError('H12 requires explicit matching deployment/cache stride')
        v.update(plan_horizon=12,horizon_adaptation=horizon_profile())
    if planning_stride is not None:
        from visuotactile.inference_planning import matched_cadence
        v['planning_cadence']=matched_cadence(saved['contract'],planning_stride)
        if cache_planning is not None and planning_stride != 12:
            raise ValueError('Offline anchor batching supports K12 only')
    if (root/'matched_offline_planning.json').exists():
        from visuotactile.offline_planning import validate_profile as validate_cache_profile
        requested=validate_cache_profile(read(root/'matched_offline_planning.json'))
        if cache_planning is not None:raise ValueError('Ambiguous old and matched offline profiles')
        if (requested['version']!='offline_matched_anchor_batch_v2'
                or requested['noise_draw_shape']!=[1,saved['contract']['horizon'],29]
                or requested['planning_interval_ticks']!=planning_stride):
            raise ValueError('Matched offline planning differs from actual frontend H/K')
        cache_planning=requested
    from visuotactile.paired_curve_diagnostics import load as load_curve_diagnostics
    curve_diagnostics=load_curve_diagnostics(root)
    if curve_diagnostics is not None:v['family_phase_diagnostics']=curve_diagnostics
    from visuotactile.effective_exposure import load as load_exposure
    exposure_policy=load_exposure(root)
    if exposure_policy:
        from visuotactile.bounded_extension import exposure50_profile
        if epochs!=60:raise ValueError('Registered effective50 rear maximum is60')
        v.update(effective_exposure=exposure_policy,bounded_extension=exposure50_profile('backend'),
            comparison_control_tick_epochs=[],minimum_control_tick_epochs=50)
    if paired_group_deck is not None:
        v['paired_group_deck'] = paired_group_deck
    v['residual_normalization_identity'] = residual_normalization(data, v)
    if cache_planning is not None:v['cache_offline_planning_profile']=cache_planning
    if frozen_visual_io is not None:v['frozen_visual_io']=frozen_visual_io
    if continuation_head_reset is not None:
        v['continuation_head_reset']=continuation_head_reset
    if fresh_recovery_weighting is not None:
        if not continue_rear or not data.get('aggregation'):
            raise ValueError('Fresh onset comparison requires an explicit aggregate backend continuation')
        v['fresh_recovery_weighting']=fresh_recovery_weighting
    sampling_path = root/'backend_episode_sampling.json'
    if paired_group_deck is not None or sampling_path.exists():
        from visuotactile.latest_takeover_sampling import sampling_plan
        contract, _ = sampling_plan(data, paired_group_deck['sampling'] if paired_group_deck is not None else read(sampling_path))
        v['episode_sampling'] = contract
    if paired_group_deck is not None:
        if v.get('episode_sampling') != paired_group_deck['sampling']:
            raise ValueError('Paired backend base replay differs from explicit group deck')
        v.update(paired_group_deck=paired_group_deck,minimum_control_tick_epochs=epochs,
            comparison_control_tick_epochs=[epochs])
        if paired_group_deck['version'] in ('paired_complete_group_decks_finite_v1', 'paired_complete_group_decks_curve_v1'):
            from visuotactile.effective_exposure import profile as exposure_profile
            v['effective_exposure'] = exposure_profile()
            v['selection'] = 'Explicit fixed training milestone; owner deploys preregistered final update; actual exposure separately recorded'
        v.pop('bounded_extension',None)
    if data.get('aggregation'):
        v['dagger_round']=max(e.get('round_index',0) for e in data['entries'].values())
    if command_data['normalization_identity'] != v['residual_normalization_identity']:
        raise ValueError('Fresh common command affine required')
    previous_rear = None
    if continue_rear:
        from visuotactile.anchor_continue import continuation_source, load_residual_continuation
        if not data.get('aggregation'):
            raise ValueError('Backend continuation requires an actual fresh DAgger aggregate')
        prior = read(source / ('backend_continuation.json' if (source/'backend_continuation.json').exists() else 'continuation.json'))
        previous_rear = Path(prior['previous_backend'])
        v['continuation_from'] = dict(path=str(previous_rear), sha256=prior['previous_backend_sha256'],
            teacher_supervision='u_expert', statistics_sha256=v['residual_statistics_sha256'],
            normalization_identity=v['residual_normalization_identity'],
            round_index=v['dagger_round'], source_group=role)
        prior_saved = continuation_source(v['continuation_from'], 'u_expert', stats, v['residual_normalization_identity'])
        if v.get('plan_horizon')==12 and prior_saved['contract'].get('horizon')==12:
            from visuotactile.horizon12 import continuation_profile
            v['horizon_adaptation']=continuation_profile()
        if prior_saved['configuration']['base_sha256'] != prior['sha256']:
            raise ValueError('Prior backend was not paired with the inherited frontend')
        candidate = TargetResidual(torch.load(stats, map_location='cpu', weights_only=False), v['fixed_residual_scales'],
            execution_adapter=v['execution_adapter'], loss_contract=v['loss_contract'],
            history_contract=v['history_contract'], output_contract=v['output_contract'],horizon=v.get('plan_horizon',24))
        if prior_saved['configuration'].get('sensor_geometry') is not None:
            from visuotactile.sensor_continuation import install_rear,VERSION
            declaration=read(root/'sensor_geometry_continuation.json')
            if declaration.get('version')!=VERSION:raise ValueError('Missing feedback geometry continuation declaration')
            v['sensor_geometry']=declaration['sensor']
            v['sensor_geometry_continuation']=VERSION
            v['sensor_geometry_continuation_admission']=install_rear(candidate,prior_saved,v['sensor_geometry'],VERSION)
        load_residual_continuation(candidate, prior_saved, v['residual_statistics_sha256'],
            head_reset=continuation_head_reset,horizon_adaptation=v.get('horizon_adaptation'))
        del candidate, prior_saved
    override=root/'sensor_training_cache_override.json'
    if override.exists():
        from visuotactile.offline_sensor_cache import resolve
        v['sensor_training_cache_override']=read(override)
        _,v['sensor_training_cache_admission']=resolve(v,v.get('sensor_geometry'))
    session = copy.deepcopy(read(root / 'session.json'))
    if (root/'transdex.json').exists():
        v['perception_encoder'] = 'transdex_C_perception_v1'
    if (root/'visual_arithmetic.json').exists():
        from visuotactile.visual_arithmetic import validate as validate_arithmetic,digest as arithmetic_digest
        v['visual_arithmetic']=validate_arithmetic(read(root/'visual_arithmetic.json'))
        v['visual_arithmetic_sha256']=arithmetic_digest(v['visual_arithmetic'])
    if (root/'matched_backend_learning_rates.json').exists():
        rates=read(root/'matched_backend_learning_rates.json')[role]
        if len(rates)!=epochs or any(type(x) is not float or x<=0 for x in rates):
            raise ValueError('Explicit matched backend rate for each epoch required')
        v['matched_learning_rates']=rates
    session.update(residual_pair=v, base_contracts={role: saved['contract']}, source_root=str(source),
        cache_deadline=session['deadline'], training_deadline=session['deadline'],
        offline_deadline=session['deadline'], source_head=v['source_commit'])
    protected = {str(p): sha256(p) for p in [front, stats, source / 'state_data/data.json',
        source / 'state_data/statistics.pt', source / 'cache_index.json']}
    if previous_rear is not None: protected[str(previous_rear)] = sha256(previous_rear)
    destination.mkdir()
    (destination / 'state_data').symlink_to(source / 'state_data', target_is_directory=True)
    (destination / 'shared_resources.json').symlink_to(root / 'shared_resources.json')
    atomic_json(destination / 'session.json', session)
    atomic_json(destination / 'configuration.json', dict(residual_pair=v))
    atomic_json(destination / 'base_identities.json', dict(protected=protected))
    child = destination / role
    child.mkdir()
    (child / 'state_data').symlink_to(source / 'state_data', target_is_directory=True)
    (child / 'nominal').mkdir()
    (child / 'training').mkdir()
    atomic_json(child / 'configuration.json', dict(residual_pair=v))
    atomic_json(child / 'session.json', dict(session, resource_root=str(destination), modality=role))
    atomic_json(destination / 'prepared.json', dict(role=role, source_frontend_sha256=sha256(front),
        command_statistics_sha256=sha256(stats), random_initialization=not continue_rear,
        inherited_student_parameters=continue_rear, continuation_from=v.get('continuation_from'),
        **({} if frozen_visual_io is None else dict(frozen_visual_io=frozen_visual_io)),
        **({'continuation_head_reset':continuation_head_reset} if continuation_head_reset is not None else {}),
        train=len(data['splits']['train']), validation=6, epochs=epochs, utc=time.time()))
    print(str(destination), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--role', choices=['A', 'B'], required=True)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--continue-rear', action='store_true')
    parser.add_argument('--planning-stride',type=int,choices=[3,6,12])
    parser.add_argument('--offline-anchor-batch',type=int,
        help='Explicit offline residual-cache DDIM anchor batch; default retains serial plans')
    parser.add_argument('--frozen-visual-io-json',type=Path,
        help='Explicit current-episode frozen-feature read profile; default retains mmap')
    parser.add_argument('--paired-group-deck-json',type=Path,
        help='Explicit own-pool60epoch complete-group deck; absent keeps equal A/B cohort requirement')
    parser.add_argument('--fresh-recovery-weighting-json',type=Path,
        help='Explicit versioned train-only legal-action phase weighting; validation stays unweighted')
    args = parser.parse_args()
    prepare(args.root, args.role, args.epochs, continue_rear=args.continue_rear,offline_anchor_batch=args.offline_anchor_batch,planning_stride=args.planning_stride,
        fresh_recovery_weighting=read(args.fresh_recovery_weighting_json) if args.fresh_recovery_weighting_json else None,
        frozen_visual_io=read(args.frozen_visual_io_json) if args.frozen_visual_io_json is not None else None,
        paired_group_deck=read(args.paired_group_deck_json) if args.paired_group_deck_json is not None else None)


if __name__ == '__main__':
    main()
