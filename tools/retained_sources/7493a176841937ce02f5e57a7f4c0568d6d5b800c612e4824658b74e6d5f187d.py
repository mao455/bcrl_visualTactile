"""CPU actual-model loading and real sensor packet test for a staged runtime variant."""
import sys,importlib.util,json,time,copy,hashlib
from pathlib import Path
import torch,numpy as np,h5py
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
R=Path('outputs/visuotactile/run/ab_next_stage_20261203_01').resolve()
O=R/'staging/reinit_shared';began=time.time();torch.set_num_threads(1)
for name,folder in [(n,'reinit_shared') for n in ['sensor_reinitialization','sensor_feedback','sensor_runtime','native_controller']]:
 spec=importlib.util.spec_from_file_location('visuotactile.'+name,R/'staging'/folder/'visuotactile'/(name+'.py'))
 mod=importlib.util.module_from_spec(spec);sys.modules['visuotactile.'+name]=mod;spec.loader.exec_module(mod)
from visuotactile.native_controller import NativeController
from visuotactile.sensor_runtime import configure_frontend,install_controller,VERSION
from types import SimpleNamespace
from visuotactile.sensor_reuse import configure as configure_reuse,current,VERSION as REUSE_VERSION
from visuotactile.sensor_feedback import OnlineGeometry
checkpoint=R/'front_geometry_B_e60_attempt01/B/training/milestone_epoch_60.pt'
assert checkpoint.exists(),'Wait for complete frontend checkpoint; never read a partial write'
saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
data=json.loads((R/'correction_round01_recovery01/learning_cache_recovery01/B/state_data/data.json').read_text())
identity='layout10_train_28817028';entry=data['entries'][identity]
reg=json.loads((R/'sensor_geometry_reinitialize_v1/registration.json').read_text())
gate=R/'staging/reinit_integration/gate.json'
config=dict(version=VERSION,frontend_sha256=sha256(checkpoint),extension=reg['estimator_extension'],gate=str(gate),gate_sha256=sha256(gate))
def digest(model):
 h=hashlib.sha256()
 for name,tensor in sorted(model.state_dict().items()):
  h.update(name.encode());h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
with h5py.File(entry['path']) as f:
 meta=json.loads(f.attrs['metadata_json']);g=f['episodes'][entry['episode']]
 base=NativeController(saved,meta,device='cpu',planning_stride=3)
 before=digest(base.model);profile=copy.deepcopy(base.model.frontend_geometry_profile)
 rejected=[]
 for field in ['version','frontend_sha256','gate_sha256']:
  bad=copy.deepcopy(config);bad[field]='bad'
  try:configure_frontend(base,bad,config['frontend_sha256'])
  except ValueError:rejected.append(field)
  else:raise AssertionError(field)
 lane=SimpleNamespace(base=base,sensor_geometry=OnlineGeometry(profile['sensor'],meta))
 controller=SimpleNamespace(models={'B':SimpleNamespace(lanes=[lane])})
 payload={'B':{'configuration':{'base_sha256':config['frontend_sha256']}}}
 try:install_controller(controller,payload,{'B':config})
 except ValueError:rejected.append('dual_without_registered_reuse')
 else:raise AssertionError('Independent rear tracker accepted')
 assert base.frontend_sensor.config==profile['sensor']
 reuse_receipt=configure_reuse(controller,payload,{'B':dict(version=REUSE_VERSION,frontend_sha256=config['frontend_sha256'])})
 receipt=install_controller(controller,payload,{'B':config})
 assert lane.sensor_geometry is base.frontend_sensor

 with np.load(R/'sensor_geometry_reinitialize_v1'/(identity+'.npz')) as z:expected=z['condition'].copy()
 observed=[]
 for tick in range(135):
  packet=dict(image=torch.from_numpy(np.concatenate([g['frames/rgb_u8'][tick].astype(np.float32)/255.,g['frames/depth_m'][tick]],axis=1))[None],
    depth_valid=torch.from_numpy(g['frames/depth_valid'][tick].astype(bool))[None],proprio=torch.from_numpy(g['obs/proprio'][tick])[None],
    actuator_target_rad=torch.from_numpy(g['obs/actuator_target_rad'][tick])[None],episode_id=torch.tensor([10]),step_id=torch.tensor([tick]))
  value=base.frontend_sensor.packet(packet)
  assert np.array_equal(value,current(lane,10,tick))
  observed.append(value)
 assert np.array_equal(np.asarray(observed),expected[:135])
 assert len(base.frontend_sensor.tracker.reinitializations)==1
 try:configure_frontend(base,config,config['frontend_sha256'])
 except ValueError:rejected.append('after_first_observation')
 else:raise AssertionError('Runtime switch accepted after observation')
 assert digest(base.model)==before and base.model.frontend_geometry_profile==profile
 report=base.inference_metrics()['frontend_sensor_geometry']
 assert report['profile']==profile and report['runtime_variant']==config and report['deployed_sensor_profile']==base.frontend_sensor.config
 assert report['deployed_sensor_profile']!=profile['sensor']
 with torch.no_grad():
  a=base.model.frontend_geometry(torch.tensor(np.asarray(observed)))
  b=base.model.frontend_geometry(torch.tensor(expected[:135]))
 assert torch.equal(a,b) and torch.isfinite(a).all()
assert not torch.cuda.is_initialized()
atomic_json(O/'gate.json',dict(passed=True,utc=time.time(),checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint),
 actual_trained_frontend_loaded=True,model_state_sha256=before,weights_exact=True,trained_profile_exact=True,
 runtime_receipt=receipt,reuse_receipt=reuse_receipt,reuse_count=lane.sensor_geometry_reuse_count,sensor_frames=135,conditions_exact=True,learned_embeddings_exact=True,
 reinitializations=base.frontend_sensor.tracker.reinitializations,rejected=rejected,production_changed=False,
 physics_episodes=0,wall_s=time.time()-began,scope='Actual trained B H12 CPU frontend; 135 real sensor frames, shared current condition exact at rear input, unchanged learned parameters; full-controller GPU and physics still pending'))
print(json.dumps(dict(passed=True,frames=135,weights_exact=True,wall_s=time.time()-began)))
