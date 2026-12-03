"""Prepare one fixed60 continuation of the current learned complete A/B pair."""
import json,time
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.trajectory_training import profile as batch_profile,budget
from visuotactile.latest_takeover_sampling import sampling_plan
from visuotactile.frozen_visual_io import mapped_profile
from visuotactile.horizon12 import continuation_profile
from visuotactile.frontend_sensor import profile as front_profile
from visuotactile.sensor_feedback import profile as rear_profile
from visuotactile.offline_planning import matched_profile
DATA=ROOT/'correction_round02_attempt01/learning_data_attempt01'
GEOMETRY=ROOT/'sensor_geometry_cache_r02_v1'

def prepare():
 assert read(DATA/'project_exit.json')['children_reaped'] and read(DATA/'project_complete.json')['stages']==2
 assert read(GEOMETRY/'complete.json')['reused']==84
 for role,h,k in [('A',24,6),('B',12,3)]:
  root=ROOT/f'correction_r02_{role}_e60_attempt01';root.mkdir(exist_ok=False)
  session=read(ROOT/'session.json');session.update(resource_root=str(root),owned_worker_roots=[str(root)],planning_hz=60/k)
  atomic_json(root/'session.json',session)
  (root/'metadata.json').symlink_to(DATA/'metadata.json')
  for data_role in 'AB':
   dest=root/data_role;dest.mkdir();atomic_json(dest/'session.json',dict(session,resource_root=str(root)))
   (dest/'shared_resources.json').symlink_to(root/'shared_resources.json')
   for name in ['state_data','cache_index.json']:(dest/name).symlink_to(DATA/data_role/name,target_is_directory=name=='state_data')
  atomic_json(root/role/'continuation.json',read(DATA/role/'continuation.json'))
  if h==12:atomic_json(root/'horizon12.json',continuation_profile())
  data=read(root/role/'state_data/data.json');_,multiplicities=sampling_plan(data,None)
  atomic_json(root/'full_trajectory_batch.json',dict(profile=batch_profile(),roles={role:dict(**budget(sum(multiplicities.values()),60),
   data_sha256=sha256(root/role/'state_data/data.json'),episode_multiplicities=multiplicities)}))
  atomic_json(root/'frontend_sensor_geometry.json',front_profile(GEOMETRY))
  atomic_json(root/'sensor_geometry_continuation.json',dict(version='preserve_trained_geometry_rebind_cache_v1',sensor=rear_profile(GEOMETRY)))
  atomic_json(root/'matched_offline_planning.json',matched_profile(16,h,k))
  atomic_json(root/'cuda_allocator_policy.json',dict(version='reclaim_unused_on_low_headroom_v1'))
  atomic_json(root/'training_milestones.json',[60]);atomic_json(root/'frozen_visual_io.json',mapped_profile())
  atomic_json(root/'registration.json',dict(utc=time.time(),role=role,H=h,K=k,ddim=16,frontend_epochs=60,backend_epochs=60,
   frontend_learning_rate=3e-5,backend_learning_rate=1e-4,dataset=read(DATA/'aggregate_complete.json'),
   original78_retained=True,original_action_proprio_geometry_affines_retained=True,all_new_successful_expert_suffixes_shared=True,
   complete_prefix=True,selection='Fixed final frontend milestone and rear comparison epoch60; validation diagnostic only',
   rationale='Current dual geometry2/8 each with unresolved physical failures; learn actual new student-state corrective suffixes',
   comparison='Complete learning cycle with added data and both components updated; not isolated data-only causality',
   nominal_profile=matched_profile(16,h,k),final_test_opened=False))
  stages=[dict(entry='ab_geometry_continuation_gate',args=['--root',str(root),'--role',role]),
   dict(entry='frontend',args=['--root',str(root),'--role',role,'--epochs','60','--full-trajectory-batch']),
   dict(entry='ab_correction_finalize',args=['finalize','--root',str(root),'--role',role,'--epochs','60']),
   dict(entry='backend_prepare',args=['--root',str(root),'--role',role,'--epochs','60','--continue-rear','--planning-stride',str(k),'--frozen-visual-io-json',str(root/'frozen_visual_io.json')]),
   dict(entry='backend_cache',args=['--root',str(root/role/'backend')]),
   dict(entry='backend_train',args=['--job','state','--root',str(root/role/'backend'/role),'--output',str(root/role/'backend'/role/'training')])]
  job=PROJECT/'configs/experiments/ab_next_stage_20261203'/f'{root.name}.json'
  atomic_json(job,dict(version='tight_project_job_v1',operation='train',resource_root=str(root),stages=stages))
  print(json.dumps(dict(role=role,job=str(job))))
if __name__=='__main__':prepare()
