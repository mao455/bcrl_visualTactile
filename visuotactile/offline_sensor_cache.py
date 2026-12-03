"""Explicit offline cache extension without altering deployed model metadata."""
import copy
from .sensor_continuation import cache_rebinding
from .sensor_feedback import validate
VERSION='frozen_front_training_sensor_cache_v1'

def resolve(configuration,deployed):
    deployed=validate(deployed)
    override=configuration.get('sensor_training_cache_override')
    if override is None:return deployed,None
    if set(override)!={'version','deployment_sensor','training_sensor'} or override['version']!=VERSION:
        raise ValueError('Unknown training-only sensor cache override')
    if deployed is None or override['deployment_sensor']!=deployed:
        raise ValueError('Training cache override is not bound to deployed sensor identity')
    training=validate(override['training_sensor'])
    audit=cache_rebinding(deployed,training)
    return training,dict(audit,version=VERSION,deployed_profile_unchanged=True,model_parameters_changed=False)

def frontend(configuration,model_profile):
    result=copy.deepcopy(model_profile)
    result['sensor'],audit=resolve(configuration,result['sensor'])
    return result,audit
