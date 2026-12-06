"""Actual sensor-history parity for an inactive, explicitly registered reuse variant."""
import copy,importlib.util,json,time
from pathlib import Path
from types import SimpleNamespace
import h5py,numpy as np,torch
from tools.ab_next_stage import ROOT,read
from visuotactile.sensor_feedback import OnlineGeometry,profile
from visuotactile.training_resources import atomic_json
from visuotactile.compact import sha256
stage=ROOT/'staging/sensor_reuse'
spec=importlib.util.spec_from_file_location('staged_sensor_reuse',stage/'visuotactile/sensor_reuse.py')
reuse=importlib.util.module_from_spec(spec);spec.loader.exec_module(reuse)
config=profile(ROOT/'sensor_geometry_cache_correction_v1');data=read(ROOT/'front_geometry_A_e60_attempt01/A/state_data/data.json')
front_sha=sha256(ROOT/'front_geometry_A_e60_attempt01/A/training/milestone_epoch_60.pt')
configuration={'A':dict(version=reuse.VERSION,frontend_sha256=front_sha)}
saved={'A':dict(configuration=dict(base_sha256=front_sha))}
rows=[];began=time.time()
for identity in data['splits']['train'][:2]:
 entry=data['entries'][identity]
 with h5py.File(entry['path']) as f:
  metadata=json.loads(f.attrs['metadata_json']);g=f['episodes'][entry['episode']]
  sensor=OnlineGeometry(config,metadata);duplicate=OnlineGeometry(config,metadata)
  lane=SimpleNamespace(base=SimpleNamespace(frontend_sensor=sensor),sensor_geometry=OnlineGeometry(config,metadata))
  controller=SimpleNamespace(models={'A':SimpleNamespace(lanes=[lane])})
  receipt=reuse.configure(controller,saved,configuration)
  count=0;differences=[];reset_exact=True
  for episode,n in [(1,len(g['obs/proprio'])),(2,13)]:
   for tick in range(n):
    image=np.concatenate([g['frames/rgb_u8'][tick].astype(np.float32)/255.,g['frames/depth_m'][tick]],axis=1)
    inputs=dict(image=image,depth_valid=g['frames/depth_valid'][tick].astype(bool),proprio=g['obs/proprio'][tick],
     actuator_target_rad=g['obs/actuator_target_rad'][tick],episode_id=episode,step_id=tick)
    front=sensor.observe(**inputs);expected=duplicate.observe(**inputs);actual=reuse.current(lane,episode,tick)
    assert np.array_equal(expected,front) and np.array_equal(expected,actual)
    differences.append(float(np.abs(expected-actual).max()));count+=1
   assert lane.sensor_geometry_reuse_count==n
  rejected=[]
  for name,call in [('duplicate',lambda:reuse.current(lane,2,12)),('future',lambda:reuse.current(lane,2,13)),
   ('wrong_episode',lambda:reuse.current(lane,3,0)),('late_configure',lambda:reuse.configure(controller,saved,configuration))]:
   try:call()
   except ValueError:rejected.append(name)
   else:raise AssertionError(name)
  rows.append(dict(identity=identity,frames=count,source_sha256=entry['source_sha256'],maximum_error=max(differences),
   current_geometry_exact=True,episode_reset_exact=True,rejected=rejected,configuration_receipt=receipt))
assert not torch.cuda.is_initialized()
atomic_json(stage/'actual_cpu_gate.json',dict(passed=True,rows=rows,wall_s=time.time()-began,utc=time.time(),production_changed=False,
 updates=0,physics_episodes=0,scope='Two actual complete RGB-D training histories plus13frame episode resets; duplicate current estimator vs shared current estimate. No GPU-controller or online throughput claim.',
 implementation_sha256=sha256(stage/'visuotactile/sensor_reuse.py')))
print(json.dumps(dict(passed=True,rows=rows,wall_s=time.time()-began)))
