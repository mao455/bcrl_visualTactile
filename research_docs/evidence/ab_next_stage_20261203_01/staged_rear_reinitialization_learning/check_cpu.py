"""Check staged rear estimator routing on actual completed training sensor histories."""
import copy,importlib.util,json,sys,time
from pathlib import Path
from types import SimpleNamespace
import h5py,numpy as np,torch
from tools.ab_next_stage import ROOT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
stage=ROOT/'staging/rear_reinit_learning';torch.set_num_threads(2)
for name in ['sensor_reinitialization','sensor_feedback','rear_sensor_runtime']:
 spec=importlib.util.spec_from_file_location('visuotactile.'+name,stage/'visuotactile'/(name+'.py'));module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
from visuotactile.sensor_feedback import OnlineGeometry
from visuotactile.rear_sensor_runtime import VERSION,install_controller
extension=read(ROOT/'sensor_geometry_reinitialize_v1/registration.json')['estimator_extension']
proof=ROOT/'staging/reinit_shared/gate.json';assert read(proof)['passed']
rows=[];rejections=[]
for role in 'AB':
 path=ROOT/f'local_feedback_{role}_e60_attempt01'/role/'backend'/role/'training/comparison_epoch_60.pt'
 saved=torch.load(path,map_location='cpu',weights_only=False)
 config=dict(version=VERSION,frontend_sha256=saved['configuration']['base_sha256'],extension=extension,gate=str(proof),gate_sha256=sha256(proof))
 identity='r04_A_291204100' if role=='A' else 'r04_A_291204104'
 source=ROOT/'correction_round04_attempt01/collect_A_attempt01'/identity/'demonstration/data.h5'
 with h5py.File(source) as f:
  metadata=json.loads(f.attrs['metadata_json']);sensor=OnlineGeometry(saved['configuration']['sensor_geometry'],metadata)
  lane=SimpleNamespace(base=SimpleNamespace(),sensor_geometry=sensor);controller=SimpleNamespace(models={role:SimpleNamespace(lanes=[lane])})
  original=copy.deepcopy(sensor.config);receipt=install_controller(controller,{role:saved},{role:config})
  assert sensor.config==original and sensor.episode is None and not sensor.records
  try:install_controller(controller,{role:saved},{role:config})
  except ValueError:rejections.append(role+' repeated installation rejected')
  else:raise AssertionError('Repeated installation accepted')
  with np.load(ROOT/'r04_sensor_reinitialize_pilot01'/(identity+'.npz')) as z:expected=z['condition'].copy()
  g=f['episodes'][identity];conditions=[]
  for tick in range(len(expected)):
   image=np.concatenate([g['frames/rgb_u8'][tick].astype(np.float32)/255.,g['frames/depth_m'][tick]],axis=1)
   value=sensor.observe(image=image,depth_valid=g['frames/depth_valid'][tick].astype(bool),proprio=g['obs/proprio'][tick],actuator_target_rad=g['obs/actuator_target_rad'][tick],episode_id=0,step_id=tick)
   assert np.array_equal(value,expected[tick]),(role,tick,float(np.abs(value-expected[tick]).max()))
   conditions.append(value)
  assert sensor.config==original
  rows.append(dict(role=role,identity=identity,frames=len(expected),conditions_exact=True,source_sha256=sha256(source),backend_sha256=sha256(path),receipt=receipt,reinitializations=sensor.tracker.reinitializations))
  for name,change in [('frontend identity',lambda c:c.update(frontend_sha256='0'*64)),('gate SHA',lambda c:c.update(gate_sha256='0'*64))]:
   bad=copy.deepcopy(config);change(bad)
   try:install_controller(controller,{role:saved},{role:bad})
   except ValueError:rejections.append(role+' '+name+' rejected')
   else:raise AssertionError(name)
 assert not torch.cuda.is_initialized()
atomic_json(stage/'cpu_gate.json',dict(passed=True,utc=time.time(),rows=rows,rejections=rejections,production_changed=False,physics_episodes=0,training_updates=0,scope='Actual completed sensor histories and routing only; complete GPU controller gate and autonomous evaluation still required'))
print(json.dumps(dict(passed=True,frames=sum(x['frames'] for x in rows),rejections=rejections)))
