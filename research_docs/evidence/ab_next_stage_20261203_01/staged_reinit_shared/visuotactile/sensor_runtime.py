"""Explicit estimator-only evaluation on unchanged learned A/B weights."""
import copy
from .compact import sha256
from .sensor_feedback import validate as validate_sensor
from .sensor_reinitialization import validate_extension,ReinitializingTracker
VERSION='frozen_shared_sensor_reinitialize_v1'

def configure_frontend(base, config, expected_frontend_sha):
    if set(config)!={'version','frontend_sha256','extension','gate','gate_sha256'} or config['version']!=VERSION:
        raise ValueError('Unknown estimator-only variant')
    if config['frontend_sha256']!=expected_frontend_sha:
        raise ValueError('Estimator-only variant frontend identity mismatch')
    import json
    if sha256(config['gate'])!=config['gate_sha256'] or not json.loads(open(config['gate']).read())['passed']:
        raise ValueError('Estimator gate identity changed or failed')
    extension=validate_extension(config['extension'])
    if not hasattr(base,'frontend_sensor') or not hasattr(base.model,'frontend_geometry'):
        raise ValueError('Estimator-only variant requires a trained geometric frontend')
    sensor=base.frontend_sensor
    if sensor.episode is not None or sensor.next_tick!=0 or sensor.records:
        raise ValueError('Cannot change estimator after control begins')
    if sensor.config.get('estimator_extension') is not None:
        raise ValueError('Estimator already extended')
    original=copy.deepcopy(sensor.config)
    deployed=validate_sensor(dict(original,estimator_extension=extension))
    if {k:v for k,v in deployed.items() if k!='estimator_extension'}!=original:
        raise ValueError('Estimator-only variant changed other sensor bindings')
    sensor.config=deployed;sensor.tracker_factory=ReinitializingTracker
    base.sensor_runtime_variant=copy.deepcopy(config)
    return dict(version=VERSION,trained_sensor_profile=original,deployed_sensor_profile=deployed,
        frontend_sha256=expected_frontend_sha,weights_changed=False,normalization_changed=False,
        action_contract_changed=False,applied_before_first_observation=True)

def install_controller(controller,saved,config):
    if set(config)!=set(saved):raise ValueError('Estimator variant roles differ')
    # A dual conditioned policy must share one causal estimate. Configure reuse first.
    for role,model in controller.models.items():
        for lane in model.lanes:
            front=getattr(lane.base,'frontend_sensor',None)
            rear=getattr(lane,'sensor_geometry',None)
            if rear is not None and (rear is not front or not hasattr(lane,'sensor_geometry_reuse')):
                raise ValueError('Dual geometry reinitialization requires registered current-estimate reuse first')
            if front is None or front.episode is not None or front.next_tick or front.records:
                raise ValueError('Estimator variant must precede every lane observation')
    receipt={}
    for role,model in controller.models.items():
        receipt[role]=[]
        for lane in model.lanes:
            value=configure_frontend(lane.base,config[role],saved[role]['configuration']['base_sha256'])
            value['feedback_shares_deployed_estimator']=getattr(lane,'sensor_geometry',None) is lane.base.frontend_sensor
            receipt[role].append(value)
    return receipt
