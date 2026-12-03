"""Register a finite near-hole-only learned adapter after matched evaluation closes."""
import json,time
from pathlib import Path
import torch
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.sensor_feedback import profile
from visuotactile.local_feedback_adapter import PROFILE
from visuotactile.offline_planning import matched_profile
from visuotactile.frozen_visual_io import mapped_profile

def prepare():
 assert read(ROOT/'frozen_rear_comparison.json')['complete']
 for attempt in read(ROOT/'frozen_rear_eval_transition.json')['attempts']:
  assert read(Path(attempt['root'])/'project_exit.json')['children_reaped']
 source=ROOT/'correction_round03_attempt01/learning_data_attempt01'
 sensor=profile(ROOT/'sensor_geometry_cache_r03_v1');chosen=read(ROOT/'correction_selection.json');jobs=[]
 for role,h,k in [('A',24,6),('B',12,3)]:
  parent=Path(chosen[role]['backend']);saved=torch.load(parent,map_location='cpu',weights_only=False)
  assert sha256(parent)==chosen[role]['backend_sha256'] and saved['configuration'].get('sensor_geometry') is None
  front=Path(saved['configuration']['base_checkpoint']);front_sha=saved['configuration']['base_sha256'];assert sha256(front)==front_sha
  root=ROOT/f'local_feedback_{role}_e60_attempt01';root.mkdir(exist_ok=False)
  session=read(ROOT/'session.json');session.update(resource_root=str(root),owned_worker_roots=[str(root)],planning_hz=60/k)
  atomic_json(root/'session.json',session);(root/'metadata.json').symlink_to(source/'metadata.json')
  for r in 'AB':
   dest=root/r;dest.mkdir();atomic_json(dest/'session.json',session)
   (dest/'shared_resources.json').symlink_to(root/'shared_resources.json')
   for name in ['state_data','cache_index.json']:(dest/name).symlink_to(source/r/name,target_is_directory=name=='state_data')
  dest=root/role;(dest/'training').mkdir();(dest/'training/best.pt').symlink_to(front)
  atomic_json(dest/'continuation.json',dict(path=str(front),sha256=front_sha,previous_backend=str(parent),previous_backend_sha256=sha256(parent)))
  atomic_json(root/'matched_offline_planning.json',matched_profile(16,h,k))
  atomic_json(root/'frozen_visual_io.json',mapped_profile())
  atomic_json(root/'cuda_allocator_policy.json',dict(version='reclaim_unused_on_low_headroom_v1'))
  atomic_json(root/'registration.json',dict(utc=time.time(),role=role,H=h,K=k,ddim=16,epochs=60,
   frontend=str(front),frontend_sha256=front_sha,parent_backend=str(parent),parent_backend_sha256=sha256(parent),
   parent_selection='Earlier complete development A matchedH24 2/8 and B genuineH12 3/8; preserve their complete inherited policies',
   sensor=sensor,adapter=PROFILE,learning_rate=1e-4,data_sha256=sha256(source/role/'state_data/data.json'),
   actual_new_ids=[r['identity'] for r in read(source/'registration.json')['admission_receipts']],
   evidence=str(ROOT/'frozen_rear_comparison.json'),evidence_sha256=sha256(ROOT/'frozen_rear_comparison.json'),
   rationale='Late correction fits improve but full-policy updates do not establish reliable autonomous improvement; learn direct measured near-hole feedback while preserving inherited far-region raw outputs on the same history',
   selection='Fixed comparison_epoch_60.pt, no validation selection;8 existing development families then evidence-led decision',
   scope='New92 data plus local197-256-256-29 adapter; frozen old frontend and rear, zero frozen geometry embedding. Not an architecture-only contrast.',
   gate='Estimated keypoint-to-estimated-current-goal distance: full<=60mm, zero>=80mm, linear between; zero when lost or stale>4ticks. Not native success or privileged stage.',
   exposure='Total legal-tick ledger and separate gate-positive gradient-eligible ledger required; zero-gate labels do not count as adapter exposure',
   formal_frontend_updates=0,formal_inherited_backend_updates=0,final_test_opened=False,expert_at_inference=False))
  stages=[dict(entry='backend_prepare',args=['--root',str(root),'--role',role,'--epochs','60','--continue-rear','--planning-stride',str(k),'--frozen-visual-io-json',str(root/'frozen_visual_io.json')]),
   dict(entry='ab_local_feedback',args=['configure','--root',str(root),'--role',role]),
   dict(entry='backend_cache',args=['--root',str(root/role/'backend')]),
   dict(entry='ab_local_feedback',args=['gate','--root',str(root),'--role',role]),
   dict(entry='backend_train',args=['--job','state','--root',str(root/role/'backend'/role),'--output',str(root/role/'backend'/role/'training')])]
  job=PROJECT/'configs/experiments/ab_next_stage_20261203'/f'{root.name}.json'
  atomic_json(job,dict(version='tight_project_job_v1',operation='train',resource_root=str(root),stages=stages));jobs.append(dict(role=role,root=str(root),job=str(job)))
 atomic_json(ROOT/'local_feedback_jobs.json',jobs);print(json.dumps(jobs))
if __name__=='__main__':prepare()
