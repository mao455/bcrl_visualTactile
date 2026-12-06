import importlib.util,json,time
from pathlib import Path
import h5py,numpy as np,torch
from visuotactile.training_resources import atomic_json
ROOT=Path('outputs/visuotactile/run/ab_next_stage_20261203_01')
spec=importlib.util.spec_from_file_location('staged_sensor_feedback',ROOT/'staging/sensor_feedback.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
torch.set_num_threads(1);profile=m.profile(ROOT/'sensor_geometry_cache_v1')
data=json.loads((ROOT/'restored72/A/state_data/data.json').read_text());rows=[]
for identity in [data['splits']['train'][0],data['splits']['train'][-1]]:
 entry=data['entries'][identity];cache=np.load(ROOT/'sensor_geometry_cache_v1'/(identity+'.npz'))['condition'];observed=[];start=time.time()
 with h5py.File(entry['path']) as f:
  metadata=json.loads(f.attrs['metadata_json']);online=m.OnlineGeometry(profile,metadata);g=f['episodes'][entry['episode']]
  for t in range(len(cache)):
   image=np.concatenate([g['frames/rgb_u8'][t].astype(np.float32)/255.,g['frames/depth_m'][t]],axis=1)
   observed.append(online.observe(image=image,depth_valid=g['frames/depth_valid'][t].astype(bool),proprio=g['obs/proprio'][t],
    actuator_target_rad=g['obs/actuator_target_rad'][t],episode_id=1,step_id=t))
 assert np.array_equal(cache,np.array(observed)),np.max(np.abs(cache-np.array(observed)))
 rows.append(dict(identity=identity,frames=len(cache),maximum_difference=0.,wall_s=time.time()-start,all_conditions_exact=True))
atomic_json(ROOT/'sensor_online_parity.json',dict(passed=True,rows=rows,no_truth_or_expert_input=True,physics_episodes=0))
print(json.dumps(rows))
