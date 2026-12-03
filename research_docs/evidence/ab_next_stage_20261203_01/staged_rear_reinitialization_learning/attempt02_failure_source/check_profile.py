"""Actual-current-sensor check of a checkpoint-bound learned estimator extension."""
import importlib.util,json,sys,time
from pathlib import Path
import h5py,numpy as np,torch
from tools.ab_next_stage import ROOT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
stage=Path(__file__).parent;torch.set_num_threads(2)
for name in ['sensor_reinitialization','sensor_feedback']:
 spec=importlib.util.spec_from_file_location('visuotactile.'+name,stage/'visuotactile'/(name+'.py'));module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
from visuotactile.sensor_feedback import OnlineGeometry,profile,validate
original=profile(ROOT/'sensor_geometry_cache_r04_v1');repaired=profile(ROOT/'sensor_geometry_reinitialize_r04_v1')
assert 'estimator_extension' not in original and repaired['estimator_extension']==read(ROOT/'sensor_geometry_reinitialize_r04_v1/registration.json')['estimator_extension']
for key in ['normalization_sha256','estimator_sha256','bridge_sha256','asset_sha256','calibration_sha256']:assert original[key]==repaired[key]
rows=[];data=read(ROOT/'correction_round04_attempt01/learning_data_attempt02/A/state_data/data.json')
for identity in ['r04_A_291204100','r04_A_291204104']:
 entry=data['entries'][identity];expected=np.load(ROOT/'sensor_geometry_reinitialize_r04_v1'/(identity+'.npz'))['condition']
 with h5py.File(entry['path']) as f:
  sensor=OnlineGeometry(repaired,json.loads(f.attrs['metadata_json']));g=f['episodes'][entry['episode']]
  for tick in range(len(expected)):
   images=np.concatenate([g['frames/rgb_u8'][tick].astype(np.float32)/255.,g['frames/depth_m'][tick]],axis=1)
   value=sensor.observe(image=images,depth_valid=g['frames/depth_valid'][tick].astype(bool),proprio=g['obs/proprio'][tick],actuator_target_rad=g['obs/actuator_target_rad'][tick],episode_id=0,step_id=tick)
   assert np.array_equal(value,expected[tick]),(identity,tick)
  logged=[r['quality']['reinitialization_attempt'] for r in sensor.records if 'reinitialization_attempt' in r['quality']]
  assert logged==sensor.tracker.reinitializations
  rows.append(dict(identity=identity,frames=len(expected),conditions_exact=True,all_attempts_logged=True,attempts=logged))
bad=dict(repaired,estimator_extension=dict(repaired['estimator_extension'],stale_trigger=6))
try:validate(bad)
except ValueError:pass
else:raise AssertionError('Unexpected altered extension')
assert not torch.cuda.is_initialized()
atomic_json(stage/'profile_cpu_gate.json',dict(passed=True,utc=time.time(),rows=rows,original_profile_unchanged=True,affine_unchanged=True,wrong_extension_rejected=True,formal_updates=0,new_physics=0,production_changed=False))
print(json.dumps(rows))
