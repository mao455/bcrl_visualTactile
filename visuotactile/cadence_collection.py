"""Explicit learned-cadence collection contract; labels remain actual expert actions."""
import json
from pathlib import Path
from .compact import sha256
from .inference_planning import backend_planning_profile
VERSION='registered_student_cadence_collection_v1'

def profile(pair, payload, stride):
    from .state_benchmark import dagger_policy_identity
    if dagger_policy_identity(payload,pair['backend'])!=pair:
        raise ValueError('Collection complete policy identity differs')
    return dict(version=VERSION,frontend_sha256=pair['frontend_sha256'],backend_sha256=pair['backend_sha256'],
        inference_planning=backend_planning_profile(payload,stride),
        teacher='Frozen local Play2Perfect expert; privileged collection only',
        supervision='Only actual expert-executed valid suffix after the existing two-tick handoff exclusion',
        frontend_targets={'A':'q_reached[t]=q[t+1]','B':'u_expert[t]'},backend_target='u_expert[t]',
        causal_history='Complete student prefix retained without expert labels; per-control-tick observations and feedback',
        training_anchor_stride=12,matched_future_cache_stride=stride,
        fallback=False,task_success_and_executor_unchanged=True)

def validate(plan):
    values=plan.get('collection_cadence')
    stride=plan.get('planning_stride',12)
    if values is None:
        if stride!=12:raise ValueError('Nondefault collection cadence requires explicit learning contract')
        return
    import torch
    from .training_expansion import read_registry,validate_expansion_spec
    from .state_benchmark import dagger_configuration
    if plan.get('kind')!='takeover' or plan.get('test_used') is not False:
        raise ValueError('Cadence collection is training-only')
    if set(values)!=set(plan['pairs']) or set(values)!=set(plan['inference_planning']):
        raise ValueError('Collection role population differs')
    for role,pair in plan['pairs'].items():
        for key in ['frontend','backend']:
            if sha256(pair[key])!=pair[key+'_sha256']:raise ValueError('Collection model changed')
        payload=torch.load(pair['backend'],map_location='cpu',weights_only=False)
        if values[role]!=profile(pair,payload,stride):raise ValueError('Collection learning contract differs')
        if plan['inference_planning'][role]!=values[role]['inference_planning']:
            raise ValueError('Collection runtime cadence differs')
    binding=plan['training_expansion_registry'];registry=read_registry(binding)
    declaration=plan['collection_registration']
    if sha256(declaration['path'])!=declaration['sha256']:raise ValueError('Collection registration changed')
    registration=json.loads(Path(declaration['path']).read_text())
    if registry['created_utc']>registration['utc'] or registration['utc']>plan['utc']:
        raise ValueError('Collection was not registered before launch')
    expected=[c for c in registration['cases'] if c['role'] in values]
    if plan['cases']!=expected or set(registration['pairs'])!={'A','B'}:
        raise ValueError('Role worker must retain every registered opportunity exactly once')
    if any(plan['pairs'][r]!=registration['pairs'][r] for r in values):
        raise ValueError('Collection selected pair differs from registration')
    for case in expected:
        spec=case['spec'];source=json.loads(Path(case['source_data']).read_text())
        if spec['training_expansion']!=binding or spec['split']!='train' or spec['cohort']!='dagger_train':
            raise ValueError('Collection family or partition differs')
        validate_expansion_spec(spec,source);dagger_configuration(case['dagger'],spec,source)
    if {c['spec']['family'] for c in expected}!=set(registry['families']):
        raise ValueError('Collection must retain all registered families')
