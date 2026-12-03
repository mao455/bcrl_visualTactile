"""Test staged sensor integration in an isolated CPU interpreter, without editing active sources."""
import sys,importlib.util,json,time,copy
from pathlib import Path
import h5py,numpy as np,torch
from visuotactile.training_resources import atomic_json
from visuotactile.compact import sha256
R=Path('outputs/visuotactile/run/ab_next_stage_20261203_01').resolve();STAGE=R/'staging/reinit_integration'
for name in ['sensor_reinitialization','sensor_feedback']:
 spec=importlib.util.spec_from_file_location('visuotactile.'+name,STAGE/'visuotactile'/(name+'.py'))
 mod=importlib.util.module_from_spec(spec);sys.modules['visuotactile.'+name]=mod;spec.loader.exec_module(mod)
from visuotactile.sensor_feedback import profile,OnlineGeometry,validate
from visuotactile.sensor_reinitialization import ReinitializingTracker
C=R/'sensor_geometry_reinitialize_v1';D=R/'correction_round01_recovery01/learning_cache_recovery01/A/state_data/data.json'
d=json.loads(D.read_text());config=profile(C);torch.set_num_threads(1);rows=[];began=time.time()
for identity in ['layout10_train_28817028','r05_A_layout10_train_28817025_phase_transport','r01_B_291203100']:
 entry=d['entries'][identity]
 with np.load(C/(identity+'.npz')) as z:expected=z['condition']
 with h5py.File(entry['path']) as f:
  meta=json.loads(f.attrs['metadata_json']);g=f['episodes'][entry['episode']];online=OnlineGeometry(config,meta);observed=[]
  for tick in range(len(expected)):
   packet=dict(image=torch.from_numpy(np.concatenate([g['frames/rgb_u8'][tick].astype(np.float32)/255.,g['frames/depth_m'][tick]],axis=1))[None],
     depth_valid=torch.from_numpy(g['frames/depth_valid'][tick].astype(bool))[None],proprio=torch.from_numpy(g['obs/proprio'][tick])[None],
     actuator_target_rad=torch.from_numpy(g['obs/actuator_target_rad'][tick])[None],episode_id=torch.tensor([10]),step_id=torch.tensor([tick]))
   observed.append(online.packet(packet))
  assert isinstance(online.tracker,ReinitializingTracker)
  assert np.array_equal(np.asarray(observed),expected),identity
  # A reset must construct a fresh tracker and bridge at actual tick0.
  packet.update(image=torch.from_numpy(np.concatenate([g['frames/rgb_u8'][0].astype(np.float32)/255.,g['frames/depth_m'][0]],axis=1))[None],
    depth_valid=torch.from_numpy(g['frames/depth_valid'][0].astype(bool))[None],proprio=torch.from_numpy(g['obs/proprio'][0])[None],
    actuator_target_rad=torch.from_numpy(g['obs/actuator_target_rad'][0])[None],episode_id=torch.tensor([11]),step_id=torch.tensor([0]))
  assert np.array_equal(online.packet(packet),expected[0]) and len(online.records)==1 and not online.tracker.reinitializations
 rows.append(dict(identity=identity,frames=len(expected),conditions_exact=True,episode_reset_exact=True))
bad=copy.deepcopy(config);bad['estimator_extension']['stale_trigger']=4
try:validate(bad)
except ValueError:rejected=True
else:raise AssertionError('Unregistered trigger accepted')
assert not torch.cuda.is_initialized()
atomic_json(STAGE/'gate.json',dict(passed=True,utc=time.time(),rows=rows,unregistered_trigger_rejected=rejected,
  implementation_sha256={name:sha256(STAGE/'visuotactile'/(name+'.py')) for name in ['sensor_feedback','sensor_reinitialization']},
  no_truth_inputs=True,production_changed=False,physics_episodes=0,wall_s=time.time()-began))
print(json.dumps(dict(passed=True,rows=rows,wall_s=time.time()-began)))
