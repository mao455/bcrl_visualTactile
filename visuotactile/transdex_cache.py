"""Nominal/visual preparation from C's own frozen terminal frontend."""
import torch

from .continuous_vision import encode_dense
from .native_data import Episode, residual_observations
from .position_control import bounded_targets


@torch.no_grad()
def cache_episode(base, record, entry, lease, *, progress, cache_identity,
                  offline_planning_profile=None, frozen_visual_io=None):
    from .compact import sha256
    from pathlib import Path
    required = {'base_checkpoint_sha256','statistics_sha256','data_sha256','residual_statistics_sha256'}
    if cache_identity is None or set(cache_identity) != required or any(
            not isinstance(v,str) or len(v)!=64 for v in cache_identity.values()):
        raise ValueError('C nominal cache requires complete own frontend/data/statistics bindings')
    if cache_identity['data_sha256'] != sha256(Path(record['source_root'])/'data.json'):
        raise ValueError('C nominal cache dataset identity changed')
    if base.training or any(p.requires_grad for p in base.parameters()):
        raise ValueError('C nominal cache requires its entirely frozen terminal frontend')
    if offline_planning_profile is None:
        raise ValueError('C cache explicitly requires the original offline anchor batch profile')
    from .offline_planning import predict_contiguous
    episode = Episode(record['source_root'], record['identity'], base.group, frozen_visual_io=frozen_visual_io)
    progress(tick=0, plans=0, phase='C_points_loaded')
    base.vision._spatial_capture = []
    try:
        with lease.block():
            conditions, anchors, visuals = encode_dense(base, record, episode=episode, return_visual=True)
            spatial = torch.cat(base.vision._spatial_capture).cpu()
    finally:
        del base.vision._spatial_capture
    if len(spatial) != len(record['time']):
        raise ValueError('C frozen point features must cover every real control tick')
    with lease.block():
        predicted = predict_contiguous(base, conditions, anchors,
            configuration=offline_planning_profile, check=lease.check)
        limits = record['joint_limits'].to(predicted.device)
        predicted = bounded_targets(predicted.flatten(0, 1), limits).reshape_as(predicted).cpu()
    result = residual_observations(entry, record['robot'], record['time'])
    n = len(record['time'])
    rows = torch.arange(n)
    ordinal, cursor = rows//12, rows%12
    indices = cursor[:, None]+torch.arange(24)[None]
    result.update(plans=predicted[ordinal[:, None], indices.clamp_max(23)], plan_valid=indices < 24,
        base=predicted[ordinal, cursor], visual=visuals['readout'].cpu(),
        target=record.get('expert_command', record['command']).cpu(), limits=record['joint_limits'].cpu(),
        identity=record['identity'], time=record['time'].cpu(),
        nominal_source='C_frozen_epoch60_EMA_DDIM16_seed7091_complete_recorded_prefix',
        history_source='strictly_past_actual_executed_targets_including_student_prefix',
        cache_identity=dict(cache_identity), cache_offline_planning_profile=offline_planning_profile)
    result['tactile']['spatial'] = spatial.repeat_interleave(2, 0)
    nominal = result['base']
    result.update(plan_cursor=cursor,
        previous_nominal=torch.cat((torch.zeros_like(nominal[:1]), nominal[:-1])),
        previous_nominal_valid=rows > 0, nominal_supervision='u_expert', q_reached=None)
    for key in ('supervision_mask', 'control_segment'):
        if key in record:
            result[key] = record[key].cpu()
    progress(tick=n, plans=len(anchors), phase='C_nominal_and_frozen_spatial_complete')
    return result
