"""Explicit deployment cadence; never reinterpret a trained checkpoint contract."""


def validate_planning_stride(stride, contract=None):
    if type(stride) is not int or stride not in (3, 6, 12):
        raise ValueError('planning_stride must be one of the integer ticks 12, 6, 3')
    if stride != 12:
        required = dict(commit=12, native_hz=60, physics_hz=120)
        if contract is None or contract.get('horizon') not in (12,24) or (contract.get('horizon')==12 and contract.get('prediction_window')!='trained_h12_v1') or any(contract.get(k) != v for k, v in required.items()):
            raise ValueError('Cadence requires a supported H12/H24, commit12, 60Hz/120Hz checkpoint')
    return stride


def planning_profile(contract, stride):
    validate_planning_stride(stride, contract)
    return dict(version=('h24_inference_cadence_v1' if contract.get('horizon',24)==24 else 'h12_inference_cadence_v1'), horizon=contract.get('horizon', 24),
        planning_stride=stride, training_cache_stride=contract.get('commit', 12),
        native_hz=contract.get('native_hz', 60), physics_hz=contract.get('physics_hz', 120),
        plan_hz=contract.get('native_hz', 60)/stride,
        inference_steps=contract.get('inference_steps'),
        scope='Frozen original weights, new deployment cadence only; no matched learning claim')


def matched_cadence(contract, stride):
    """New backend cache/deployment identity; source frontend contract is unchanged."""
    validate_planning_stride(stride, contract)
    result = dict(version='matched_nominal_cadence_v1', horizon=contract['horizon'],
        planning_stride=stride, frontend_commit=contract['commit'],
        native_hz=contract['native_hz'], physics_hz=contract['physics_hz'],
        inference_steps=contract['inference_steps'], sampler_seed=7091)
    if contract['horizon']==12:result['frontend_prediction_window']=contract['prediction_window']
    return result


def validate_matched_cadence(value, contract=None):
    if value is None: return None
    if not isinstance(value,dict): raise ValueError('Explicit matched cadence mapping required')
    if contract is None:
        contract=dict(horizon=value.get('horizon'), commit=value.get('frontend_commit'),
            native_hz=value.get('native_hz'),physics_hz=value.get('physics_hz'),
            inference_steps=value.get('inference_steps'))
        if value.get('horizon')==12:contract['prediction_window']=value.get('frontend_prediction_window')
    if value != matched_cadence(contract, value.get('planning_stride')):
        raise ValueError('Matched nominal cadence identity differs')
    if value['horizon'] not in (12,24) or value['inference_steps']!=16:
        raise ValueError('Matched cache requires supported horizon and DDIM16')
    return dict(value)


def backend_planning_profile(payload, stride):
    contract=payload['contract']
    cadence=validate_matched_cadence(payload.get('configuration',{}).get('planning_cadence'),contract)
    if cadence is None: return planning_profile(contract,stride)
    if stride != cadence['planning_stride']:
        raise ValueError('Deployment stride differs from matched backend cache/training')
    return dict(version='matched_backend_deployment_v1',horizon=cadence['horizon'],
        planning_stride=stride,training_cache_stride=stride,frontend_commit=contract['commit'],
        native_hz=contract['native_hz'],physics_hz=contract['physics_hz'],
        plan_hz=contract['native_hz']/stride,inference_steps=contract['inference_steps'],
        planning_cadence=cadence,scope='Frozen source frontend; newly trained backend with matching nominal cache cadence')
