"""Explicit H24 parameter initialization of a genuinely trained H12 policy."""
import json
from pathlib import Path
import torch
from .position_control import continuous_image_contract


def profile():
    return dict(version='h24_to_trained_h12_v1',source_horizon=24,horizon=12,
        training_anchor_stride=12,geometry_supervision_ticks=12,
        frontend='All EMA parameters and normalization tensors copied exactly; denoising and loss directly use12 slots',
        backend='All parameters copied; only plan_position.weight takes first12 rows; 32 feedback tokens and one summary retained',
        requires_training_before_deployment=True)


def continuation_profile():
    return dict(version='trained_h12_continuation_v1',source_horizon=12,horizon=12,
        training_anchor_stride=12,geometry_supervision_ticks=12,
        frontend='Copy every trained H12 EMA tensor and affine exactly; continue genuine12-slot denoising',
        backend='Copy every trained H12 rear tensor exactly, including all12 position rows',
        requires_training_before_deployment=True)


def validate(value):
    if value not in (profile(),continuation_profile()): raise ValueError('Explicit H12 transfer or continuation required')
    return dict(value)


def load_profile(root):
    path=Path(root)/'horizon12.json'
    return validate(json.loads(path.read_text())) if path.exists() else None


def initialize_frontend(model,source,spec):
    validate(spec)
    supervision=model.contract['supervision']
    if (model.contract!=continuous_image_contract(supervision,12)
            or source['contract']!=continuous_image_contract(supervision,spec['source_horizon'])
            or source.get('updates',0)<1):
        raise ValueError('Trained registered source horizon and H12 target with identical supervision required')
    if spec==continuation_profile():
        from .models.native_dp import load_policy
        checked=load_policy(source);assert checked.horizon==12;del checked
    model.load_state_dict(source['ema'],strict=True)
    if not all(torch.equal(v.detach().cpu(),source['ema'][k].detach().cpu()) for k,v in model.state_dict().items()):
        raise ValueError('Frontend parameter transfer differs')
    return dict(profile=spec,source_updates=source['updates'],copied_tensors=len(source['ema']),
        unmatched_tensors=[],all_tensors_exact=True,optimizer_state_restored=False,
        normalization_changed=False,output_truncation=False,new_optimizer_updates=0)


def transfer_backend_state(model,saved,state,spec):
    validate(spec)
    if spec==continuation_profile():
        validate_trained_backend(saved)
        if model.horizon!=12 or state['plan_position.weight'].shape!=(12,model.width):
            raise ValueError('H12 continuation must retain all12 position rows')
        return dict(state)
    if (saved['contract']['horizon']!=24 or model.horizon!=12
            or state['plan_position.weight'].shape!=(24,model.width)):
        raise ValueError('Backend horizon transfer must be explicit24 to12')
    state=dict(state)
    state['plan_position.weight']=state['plan_position.weight'][:12].clone()
    return state


def validate_trained_backend(payload):
    cfg=payload.get('configuration',{})
    validate(cfg.get('horizon_adaptation'))
    if (payload.get('updates',0)<1 or cfg.get('plan_horizon')!=12
            or cfg.get('architecture',{}).get('plan_tokens')!=12
            or cfg.get('planning_cadence',{}).get('horizon')!=12
            or cfg.get('continuation_audit',{}).get('horizon_adaptation')!=cfg.get('horizon_adaptation')):
        raise ValueError('H12 backend requires actual matching cache/training and migration receipts')
