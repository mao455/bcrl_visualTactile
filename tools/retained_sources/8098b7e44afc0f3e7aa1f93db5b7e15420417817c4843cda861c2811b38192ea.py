"""Register four fixed-frontend fits with a shared actual optimizer-step budget."""
import copy,json,time
from pathlib import Path
import torch
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.native_data import visual_records
from visuotactile.bounded_extension import rear_group_boundaries
from visuotactile.sensor_feedback import profile
from visuotactile.offline_planning import matched_profile
from visuotactile.frozen_visual_io import mapped_profile
from visuotactile.offline_sensor_cache import VERSION

def prepare():
 torch.set_num_threads(2)
 sources=dict(old=ROOT/'correction_round02_attempt01/learning_data_attempt01',new=ROOT/'correction_round03_attempt01/learning_data_attempt01')
 assert read(sources['new']/'project_exit.json')['children_reaped']
 assert read(ROOT/'sensor_geometry_cache_r03_v1/complete.json')['reused']==93
 boundaries={};populations={}
 for variant,source in sources.items():
  data=read(source/'A/state_data/data.json');records=visual_records(source/'A/state_data',data['splits']['train'],'G00',device='cpu')
  masks={i:records[i]['supervision_mask'] for i in data['splits']['train']}
  bdata=read(source/'B/state_data/data.json');assert bdata['splits']==data['splits']
  brecords=visual_records(source/'B/state_data',bdata['splits']['train'],'G00',device='cpu')
  assert all(torch.equal(mask,brecords[i]['supervision_mask']) for i,mask in masks.items())
  del brecords
  boundaries[variant]=rear_group_boundaries(masks,maximum_epochs=32,seed=2026111404)
  populations[variant]=dict(episodes=len(masks),legal_ticks=sum(int(m.sum()) for m in masks.values()))
  del records,masks
 common=set(boundaries['old'])&set(boundaries['new'])
 eligible=[n for n in common if 1850<=n<=2000];assert eligible,'No common bounded update stop'
 updates=max(eligible)
 experiment=dict(utc=time.time(),updates=updates,populations=populations,
  boundaries={v:boundaries[v][updates] for v in sources},maximum_epochs=32,
  selection='Largest common whole-group update boundary between1850 and2000, selected before training; deploy last.pt',
  rationale='Late post-subgoal failure and successful actual expert suffixes; isolate additional labels with frozen current frontends and equal optimizer steps',
  comparison='Within each role: same R02 parent, frozen frontend, deployment geometry, learning rate and optimizer seed; new shared suffix pool versus original87 train pool; no independent-test use',
  frontend_updates=0,minimum50_exposure_claim=False,final_test_opened=False)
 atomic_json(ROOT/'frozen_rear_experiment.json',experiment)
 pairs=read(ROOT/'correction_round03_selection.json');jobs=[]
 for variant,source in sources.items():
  for role,h,k in [('A',24,6),('B',12,3)]:
   pair=pairs[role];root=ROOT/f'r03_frozen_{variant}_{role}_attempt01';root.mkdir(exist_ok=False)
   parent=torch.load(pair['backend'],map_location='cpu',weights_only=False);sensor=parent['configuration']['sensor_geometry']
   front=torch.load(pair['frontend'],map_location='cpu',weights_only=False)
   assert sensor==front['configuration']['frontend_sensor_geometry']['sensor']
   assert sha256(pair['backend'])==pair['backend_sha256'] and sha256(pair['frontend'])==pair['frontend_sha256']
   session=read(ROOT/'session.json');session.update(resource_root=str(root),owned_worker_roots=[str(root)],planning_hz=60/k)
   atomic_json(root/'session.json',session);(root/'metadata.json').symlink_to(source/'metadata.json')
   for r in 'AB':
    dest=root/r;dest.mkdir();atomic_json(dest/'session.json',session)
    (dest/'shared_resources.json').symlink_to(root/'shared_resources.json')
    for name in ['state_data','cache_index.json']:(dest/name).symlink_to(source/r/name,target_is_directory=name=='state_data')
   dest=root/role;(dest/'training').mkdir();(dest/'training/best.pt').symlink_to(pair['frontend'])
   atomic_json(dest/'continuation.json',dict(path=pair['frontend'],sha256=pair['frontend_sha256'],previous_backend=pair['backend'],previous_backend_sha256=pair['backend_sha256']))
   atomic_json(root/'sensor_geometry_continuation.json',dict(version='preserve_trained_geometry_rebind_cache_v1',sensor=sensor))
   if variant=='new':atomic_json(root/'sensor_training_cache_override.json',dict(version=VERSION,deployment_sensor=sensor,training_sensor=profile(ROOT/'sensor_geometry_cache_r03_v1')))
   atomic_json(root/'matched_offline_planning.json',matched_profile(16,h,k))
   atomic_json(root/'cuda_allocator_policy.json',dict(version='reclaim_unused_on_low_headroom_v1'))
   atomic_json(root/'frozen_visual_io.json',mapped_profile())
   atomic_json(root/'registration.json',dict(experiment,role=role,variant=variant,H=h,K=k,ddim=16,learning_rate=1e-4,
    frozen_frontend=pair['frontend'],frozen_frontend_sha256=pair['frontend_sha256'],parent_backend=pair['backend'],parent_backend_sha256=pair['backend_sha256'],
    deployment_sensor=sensor,data_sha256=sha256(source/role/'state_data/data.json'),
    matched_update_stop=dict(updates=updates,boundary=boundaries[variant][updates])))
   stages=[dict(entry='backend_prepare',args=['--root',str(root),'--role',role,'--epochs','32','--continue-rear','--planning-stride',str(k),'--frozen-visual-io-json',str(root/'frozen_visual_io.json')]),
    dict(entry='ab_frozen_rear',args=['configure','--root',str(root),'--role',role]),
    dict(entry='backend_cache',args=['--root',str(root/role/'backend')]),
    dict(entry='ab_frozen_rear',args=['gate','--root',str(root),'--role',role]),
    dict(entry='backend_train',args=['--job','state','--root',str(root/role/'backend'/role),'--output',str(root/role/'backend'/role/'training')])]
   job=PROJECT/'configs/experiments/ab_next_stage_20261203'/f'{root.name}.json'
   atomic_json(job,dict(version='tight_project_job_v1',operation='train',resource_root=str(root),stages=stages))
   jobs.append(dict(role=role,variant=variant,job=str(job)))
 atomic_json(ROOT/'frozen_rear_jobs.json',jobs);print(json.dumps(dict(experiment=experiment,jobs=jobs)))
if __name__=='__main__':prepare()
