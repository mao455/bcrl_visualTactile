"""Optional current-sensor reacquisition for a frozen rear-only local adapter."""
import copy,json
from .compact import sha256
from .sensor_reinitialization import validate_extension,ReinitializingTracker
VERSION='frozen_rear_sensor_reinitialize_v1'

def validate_request(saved,config):
 if set(config)!={'version','frontend_sha256','extension','gate','gate_sha256'} or config['version']!=VERSION:
  raise ValueError('Unknown rear estimator variant')
 if config['frontend_sha256']!=saved['configuration']['base_sha256']:
  raise ValueError('Rear estimator frontend binding differs')
 if sha256(config['gate'])!=config['gate_sha256'] or not json.loads(open(config['gate']).read())['passed']:
  raise ValueError('Rear estimator gate changed or failed')
 if saved['configuration'].get('local_feedback_adapter') is None or saved['configuration'].get('sensor_geometry') is None:
  raise ValueError('Rear estimator variant requires the frozen local-feedback architecture')
 return validate_extension(config['extension'])

def install_controller(controller,saved,config):
 if set(config)!=set(saved) or set(config)!=set(controller.models):raise ValueError('Estimator roles differ')
 checked={role:validate_request(saved[role],config[role]) for role in config}
 for role,model in controller.models.items():
  for lane in model.lanes:
   rear=getattr(lane,'sensor_geometry',None)
   if hasattr(lane.base,'frontend_sensor') or rear is None:
    raise ValueError('Rear-only variant cannot replace a frontend or shared estimator')
   if rear.config!=saved[role]['configuration']['sensor_geometry']:
    raise ValueError('Trained rear sensor profile differs')
   if rear.episode is not None or rear.next_tick or rear.records or hasattr(rear,'runtime_variant'):
    raise ValueError('Estimator must be selected once before the first observation')
 receipts={}
 for role,model in controller.models.items():
  receipts[role]=[]
  for lane in model.lanes:
   sensor=lane.sensor_geometry;sensor.tracker_factory=ReinitializingTracker;sensor.runtime_variant=copy.deepcopy(config[role])
   receipts[role].append(dict(version=VERSION,trained_sensor_profile=copy.deepcopy(sensor.config),deployed_estimator_extension=checked[role],
    frontend_sha256=config[role]['frontend_sha256'],weights_changed=False,normalization_changed=False,action_contract_changed=False,
    applied_before_first_observation=True,frontend_geometry_absent=True,current_sensor_only=True))
 return receipts
