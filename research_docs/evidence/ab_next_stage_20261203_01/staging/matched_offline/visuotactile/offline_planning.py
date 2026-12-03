"""Opt-in batching of independent offline plans on the native 5 Hz clock.

Conditions must already contain the current model's full causal 60 Hz history.
This changes denoiser batch shape, not history, supervision or optimizer steps.
The ordinary trainer/online controller do not import or enable this candidate.
"""
import torch

VERSION = 'offline_contiguous_anchor_batch_v1'
SEED = 7091
COMMIT = 12


def profile(max_anchors):
    if type(max_anchors) is not int or not 1 <= max_anchors <= 128:
        raise ValueError('Explicit integer offline anchor batch in [1,128] required')
    return dict(version=VERSION, max_anchors=max_anchors, seed=SEED,
        planning_interval_ticks=COMMIT, inference_steps=16, clip_sample=False,
        scheduler_index_mode='host', noise_draw_shape=[1, 24, 29],
        same_generator_per_row=True, split_at_missing_anchors=True,
        scope='offline inference only; unchanged full causal history and optimizer budget')


def matched_profile(max_anchors, horizon, planning_stride):
    original=profile(max_anchors)
    if type(horizon) is not int or horizon not in (12,24) or type(planning_stride) is not int or planning_stride not in (3,6,12):
        raise ValueError('Explicit H12/H24 and K3/K6/K12 required')
    return dict(original,version='offline_matched_anchor_batch_v2',
        planning_interval_ticks=planning_stride,noise_draw_shape=[1,horizon,29])


def validate_profile(value):
    if isinstance(value,dict) and value.get('version')=='offline_matched_anchor_batch_v2':
        shape=value.get('noise_draw_shape')
        if not isinstance(shape,list) or len(shape)!=3:raise ValueError('Explicit noise draw shape required')
        expected=matched_profile(value.get('max_anchors'),shape[1],value.get('planning_interval_ticks'))
    else:expected=profile(value.get('max_anchors')) if isinstance(value,dict) else None
    if not isinstance(value, dict) or value != expected:
        raise ValueError('Exact registered offline planning profile required')
    return value


def contiguous_blocks(ticks, max_anchors, planning_interval=COMMIT):
    """Return half-open row ranges, never joining across an unlabelled plan."""
    profile(max_anchors)
    if type(planning_interval) is not int or planning_interval not in (3,6,12):
        raise ValueError('Unsupported planning interval')
    if (not ticks or any(type(t) is not int or t < 0 or t % planning_interval for t in ticks)
            or ticks != sorted(set(ticks))):
        raise ValueError('Increasing unique integer anchors on the native planning clock required')
    blocks = []
    start = 0
    for index in range(1, len(ticks)):
        if index - start == max_anchors or ticks[index] != ticks[index-1] + planning_interval:
            blocks.append((start, index))
            start = index
    blocks.append((start, len(ticks)))
    return blocks


@torch.no_grad()
def predict_contiguous(model, conditions, anchors, *, configuration, check=None, receipt=None):
    """Preserve individual (1,H,29) random draws, including prefix/gap draws.

NativePolicy.predict's generator-list path draws rows sequentially. Repeating
the *same* generator here preserves the serial random stream on CUDA as well
as CPU. A scalar-generator batched randn is intentionally not equivalent.
CUDA denoiser kernels can still change floating-point rounding; live acceptance
is required. No random draw is made beyond the last supervised planning tick.
"""
    config = validate_profile(configuration)
    horizon=config['noise_draw_shape'][1];stride=config['planning_interval_ticks']
    if (model.horizon != horizon or model.training or anchors.ndim != 1
            or anchors.dtype != torch.long or conditions.ndim != 2
            or len(conditions) != len(anchors)):
        raise ValueError('Eval-only matched-horizon model and aligned condition/long anchor rows required')
    ticks = anchors.detach().cpu().tolist()
    blocks = contiguous_blocks(ticks, config['max_anchors'],stride)
    generator = torch.Generator(device=conditions.device).manual_seed(SEED)
    cursor = 0
    skipped = 0
    plans = []
    for lo, hi in blocks:
        while cursor < ticks[lo]:
            if check is not None:
                check()
            torch.randn((1, model.horizon, 29), device=conditions.device, generator=generator)
            cursor += stride
            skipped += 1
        if check is not None:
            check()
        plans.append(model.predict(conditions[lo:hi], [generator] * (hi-lo),
            inference_steps=16, clip_sample=False, scheduler_index_mode='host'))
        cursor = ticks[hi-1] + stride
    if receipt is not None:
        receipt.update(profile=config, supervised_anchors=len(ticks), skipped_noise_draws=skipped,
            total_noise_draws=skipped+len(ticks), predict_calls=len(blocks),
            denoiser_calls=16*len(blocks), block_sizes=[hi-lo for lo, hi in blocks],
            first_anchor=ticks[0], last_anchor=ticks[-1])
    return torch.cat(plans)
