"""Opt-in loss weights for actual fresh-cohort expert recovery onsets.

This does not change sampling, validation, histories, supervision eligibility,
or the fixed physical-tick optimizer denominator.
"""
import math

import torch

from .anchor_sampling import recovery_prefix_rows, supervision_rows
from .fresh_contracts import FRESH_AGGREGATE_CONTRACT, residual_normalization
from .residual_tick_window import TICK_WINDOW_CONTRACT


FRESH_RECOVERY_WEIGHTING_VERSION = 'fresh_actual_takeover_onset_weighting_v1'
GRASP_STAGE_WEIGHTING_VERSION = 'fresh_early_grasp_control_weighting_v1'
SENSOR_SUFFIX_WEIGHTING_VERSION = 'actual_sensor_teacher_new_suffix_weighting_v1'


def fresh_recovery_weighting_config(value):
    if value is None:
        return None
    if isinstance(value,dict) and value.get('version')==SENSOR_SUFFIX_WEIGHTING_VERSION:
        if set(value)!={'version','backend_weight','source_sha256'}:
            raise ValueError('Sensor suffix weighting requires exact source bindings')
        weight=value['backend_weight'];sources=value['source_sha256']
        if (isinstance(weight,bool) or not isinstance(weight,(int,float)) or not math.isfinite(weight) or weight<1
                or not isinstance(sources,dict) or not sources
                or any(not isinstance(i,str) or not isinstance(d,str) or len(d)!=64 for i,d in sources.items())):
            raise ValueError('Invalid sensor suffix weight or source identity')
        return dict(value,source_sha256=dict(sources))
    if (not isinstance(value, dict)
            or set(value) != {'version', 'ticks', 'backend_weight'}
            or value['version'] not in (FRESH_RECOVERY_WEIGHTING_VERSION,GRASP_STAGE_WEIGHTING_VERSION)):
        raise ValueError('Unknown fresh recovery weighting contract')
    ticks, weight = value['ticks'], value['backend_weight']
    if isinstance(ticks, bool) or not isinstance(ticks, int) or ticks < 1:
        raise ValueError('Fresh recovery ticks must be a positive integer')
    if (isinstance(weight, bool) or not isinstance(weight, (int, float))
            or not math.isfinite(weight) or weight < 1):
        raise ValueError('Fresh recovery backend weight must be finite and at least one')
    return dict(value)


def fresh_recovery_exposure(records, masks, counts, contract):
    """Count real legal observations separately from their loss weight mass."""
    contract = fresh_recovery_weighting_config(contract)
    if contract is None:
        raise ValueError('Fresh recovery exposure requires an explicit contract')
    if any(i not in masks or isinstance(n, bool) or not isinstance(n, int) or n < 0
            for i, n in counts.items()):
        raise ValueError('Fresh recovery exposure requires audited masks and episode counts')
    legal = sum(int(supervision_rows(records[i])[0].sum()) * n for i, n in counts.items())
    initial = sum(int(masks[i].sum()) * n for i, n in counts.items())
    extra=({'weighted_phase':'Every actual legal tick in the explicitly bound new sensor-teacher suffixes; old records retain unit weight',
            'weighted_actual_source_supervised_ticks':initial}
           if contract['version']==SENSOR_SUFFIX_WEIGHTING_VERSION else {})
    return dict(contract=contract, supervised_ticks=legal,
        initial_recovery_supervised_ticks=initial, remaining_supervised_ticks=legal-initial,
        loss_weight_mass=legal+(contract['backend_weight']-1)*initial,
        loss_weight_mass_is_exposure=False, episode_draws=sum(counts.values()),**extra,
        **(dict(weighted_phase='all legal control ticks before the episode tick cutoff, including original demonstrations')
            if contract['version']==GRASP_STAGE_WEIGHTING_VERSION else {}))


def fresh_recovery_plan(data, configuration, records):
    """Validate the actual aggregate and build train-only, legal onset masks.

    Missing opt-in leaves all historical paths untouched. Original episodes are
    identified only by the frozen normalizer population; every extra episode
    must declare an actual expert takeover with explicit control provenance.
    """
    contract = fresh_recovery_weighting_config(configuration.get('fresh_recovery_weighting'))
    if contract is None:
        return None, {}, None
    if contract['version']==SENSOR_SUFFIX_WEIGHTING_VERSION:
        from .sensor_takeover_data_contract import FRESH_SENSOR_TAKEOVER_AGGREGATE_CONTRACT
        from .local_feedback_adapter import CENTER_PROFILE
        if (configuration.get('fresh_data_contract')!=FRESH_SENSOR_TAKEOVER_AGGREGATE_CONTRACT
                or configuration.get('local_feedback_adapter')!=CENTER_PROFILE
                or configuration.get('tick_window_contract')!=TICK_WINDOW_CONTRACT
                or any(configuration.get(k) is not None for k in ['recovery_prefix','sampling_strata','recorded_shadow_supervision','sensor_teacher_supervision'])
                or data.get('sampling_strata') is not None):
            raise ValueError('Sensor suffix weighting requires unchanged actual-label center-local learning')
        residual_normalization(data,configuration)
        new=data['aggregation']['new_training_ids']
        expected={i:data['entries'][i]['source_sha256'] for i in new}
        if contract['source_sha256']!=expected:
            raise ValueError('Sensor suffix weighting cannot substitute, omit or add source identities')
        masks={}
        for identity in data['splits']['train']:
            if identity not in records:raise ValueError('Missing actual training history')
            record=records[identity];legal,_=supervision_rows(record)
            if len(legal)!=len(record['robot']) or not legal.any():raise ValueError('Missing aligned actual labels')
            if identity in new:
                entry=data['entries'][identity]
                if (entry.get('trajectory_kind')!='expert_takeover_v1'
                        or entry.get('teacher_observation_source')!='repaired_rgbd_fk_actor140_v1'
                        or not {'supervision_mask','control_segment','time'}<=set(record)):
                    raise ValueError('Weighted labels require actual sensor-teacher authority')
                masks[identity]=legal.cpu().clone()
            else:masks[identity]=torch.zeros(len(legal),dtype=torch.bool)
        return contract,masks,fresh_recovery_exposure(records,masks,{i:1 for i in masks},contract)
    if configuration.get('fresh_data_contract') != FRESH_AGGREGATE_CONTRACT:
        raise ValueError('Fresh recovery weighting requires the fresh actual-takeover aggregate')
    if (data.get('sampling_strata') is not None or configuration.get('sampling_strata') is not None
            or configuration.get('recovery_prefix') is not None):
        raise ValueError('Fresh recovery weighting cannot change sampling or combine legacy recovery_prefix')
    if configuration.get('tick_window_contract') != TICK_WINDOW_CONTRACT:
        raise ValueError('Fresh recovery weighting requires the unchanged fixed128 tick window')
    residual_normalization(data, configuration)
    originals = set(data['normalization_train_ids'])
    masks = {}
    for identity in data['splits']['train']:
        if identity not in records:
            raise ValueError('Fresh recovery training record is missing')
        record = records[identity]
        if contract['version']==GRASP_STAGE_WEIGHTING_VERSION:
            if identity not in originals and (data['entries'][identity].get('trajectory_kind')!='expert_takeover_v1'
                    or not {'supervision_mask','control_segment','time'}<=set(record)):
                raise ValueError('Grasp-stage corrections require actual expert control provenance')
            legal,_=supervision_rows(record)
            if len(legal)!=len(record['robot']) or not legal.any():
                raise ValueError('Grasp-stage record has no aligned legal expert ticks')
            masks[identity]=(legal.cpu() & (torch.arange(len(legal))<contract['ticks']))
            continue
        if identity in originals:
            masks[identity] = torch.zeros(len(record['robot']), dtype=torch.bool)
            continue
        entry = data['entries'][identity]
        if (entry.get('trajectory_kind') != 'expert_takeover_v1'
                or not {'supervision_mask', 'control_segment', 'time'} <= set(record)):
            raise ValueError('Fresh recovery corrections require actual expert control provenance')
        legal, _ = supervision_rows(record)
        if len(legal) != len(record['robot']) or not legal.any():
            raise ValueError('Fresh recovery correction has no aligned legal expert ticks')
        masks[identity] = recovery_prefix_rows(record, contract['ticks']).cpu()
    population = fresh_recovery_exposure(records, masks, {i: 1 for i in masks}, contract)
    return contract, masks, population
