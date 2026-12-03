"""Explicit same-observation geometry reuse for frozen complete policies."""
import copy
import numpy as np
VERSION='current_front_geometry_feedback_reuse_v1'

def configure(controller,saved,configuration):
 if set(configuration)!=set(saved):raise ValueError('Reuse role population differs')
 receipts={}
 for role,model in controller.models.items():
  spec=configuration[role];payload=saved[role]
  expected=dict(version=VERSION,frontend_sha256=payload['configuration']['base_sha256'])
  if spec!=expected:raise ValueError('Explicit frozen frontend reuse identity differs')
  receipts[role]=[]
  for lane in model.lanes:
   front=getattr(lane.base,'frontend_sensor',None);rear=getattr(lane,'sensor_geometry',None)
   if front is None or rear is None or front.config!=rear.config or front.calibration!=rear.calibration:
    raise ValueError('Current front and feedback estimators must have identical profiles/calibration')
   if any(s.episode is not None or s.next_tick or s.records for s in [front,rear]):
    raise ValueError('Reuse must be installed before any observation')
   lane.sensor_geometry=front;lane.sensor_geometry_reuse=copy.deepcopy(spec)
   lane.sensor_geometry_reuse_count=0;lane.sensor_geometry_reuse_last=None
   receipts[role].append(dict(installed_before_first_observation=True,weights_changed=False,profile=spec))
 return dict(version=VERSION,roles=receipts,extra_estimator_evaluations=0)

def current(controller,episode,tick):
 if not hasattr(controller,'sensor_geometry_reuse'):raise ValueError('Geometry reuse is not registered')
 sensor=controller.base.frontend_sensor
 if controller.sensor_geometry is not sensor or sensor.episode!=episode or sensor.next_tick!=tick+1 or not sensor.records:
  raise ValueError('Current frontend estimate is unavailable')
 row=sensor.records[-1]
 if row['episode']!=episode or row['tick']!=tick:raise ValueError('Stale geometry cannot enter feedback')
 key=(episode,tick)
 if controller.sensor_geometry_reuse_last==key:raise ValueError('Duplicate feedback geometry claim')
 previous=controller.sensor_geometry_reuse_last
 if previous is None or previous[0]!=episode:
  if tick!=0:raise ValueError('Reuse episode must begin at tick0')
  controller.sensor_geometry_reuse_count=0
 elif previous!=(episode,tick-1):raise ValueError('Skipped feedback geometry claim')
 value=np.asarray(row['condition'],dtype=np.float32)
 if value.shape!=(52,) or not np.isfinite(value).all():raise ValueError('Invalid current geometry')
 controller.sensor_geometry_reuse_last=key;controller.sensor_geometry_reuse_count+=1
 return value.copy()
