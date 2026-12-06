"""Explicit deployment cadence; never reinterpret a trained checkpoint contract."""


def validate_planning_stride(stride, contract=None):
    if type(stride) is not int or stride not in (3, 6, 12):
        raise ValueError('planning_stride must be one of the integer ticks 12, 6, 3')
    if stride != 12:
        required = dict(horizon=24, commit=12, native_hz=60, physics_hz=120)
        if contract is None or any(contract.get(k) != v for k, v in required.items()):
            raise ValueError('Cadence-only inference requires the original H24/commit12/60Hz/120Hz checkpoint')
    return stride


def planning_profile(contract, stride):
    validate_planning_stride(stride, contract)
    return dict(version='h24_inference_cadence_v1', horizon=contract.get('horizon', 24),
        planning_stride=stride, training_cache_stride=contract.get('commit', 12),
        native_hz=contract.get('native_hz', 60), physics_hz=contract.get('physics_hz', 120),
        plan_hz=contract.get('native_hz', 60)/stride,
        inference_steps=contract.get('inference_steps'),
        scope='Frozen original weights, new deployment cadence only; no matched learning claim')
