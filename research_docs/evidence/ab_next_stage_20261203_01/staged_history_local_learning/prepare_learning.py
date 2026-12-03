"""Stage a finite causal geometry-history adapter; require completed center-gate outcomes and explicit decision."""
import json,time
from pathlib import Path
import torch
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.sensor_feedback import profile
from visuotactile.local_feedback_adapter import HISTORY_PROFILE as PROFILE
from visuotactile.offline_planning import matched_profile
from visuotactile.frozen_visual_io import mapped_profile

def prepare():
 assert read(ROOT/'center_local_r04_audit_v1/summary.json')['complete']
 assert read(ROOT/'history_local_installation.json')['installed']
 assert read(ROOT/'rear_reinitialize_r04_audit_v1/summary.json')['complete']
 assert read(ROOT/'history_local_r04_learning_decision.json')['proceed'] is True
 assert read(ROOT/'rear_reinitialize_gate_r04_attempt02/result.json')['passed']
 assert read(ROOT/'frozen_history_gpu_window01/result.json')['passed']
 assert read(ROOT/'frozen_history_production_installation.json')['installed']
 assert read(ROOT/'correction_round04_attempt01/audit_v1/summary.json')['admitted_corrections']>0
 for attempt in read(ROOT/'correction_round04_attempt01/transition.json')['attempts']:
  assert read(Path(attempt['root'])/'project_exit.json')['children_reaped']
 source=ROOT/'correction_round04_attempt01/learning_data_attempt02'
 sensor=profile(ROOT/'sensor_geometry_reinitialize_r04_v1');chosen=read(ROOT/'correction_selection.json');jobs=[]
 actual_ids=[r['identity'] for r in read(source/'registration.json')['admission_receipts']]
 import numpy as np
 from visuotactile.native_data import visual_records
 from visuotactile.local_feedback_adapter import measured_gate
 records=visual_records(source/'A/state_data',actual_ids,'G00',device='cpu')
 geometry={r['identity']:r for r in read(ROOT/'sensor_geometry_reinitialize_r04_v1/complete.json')['episodes']}
 eligibility=[]
 for identity in actual_ids:
  entry=geometry[identity];assert sha256(entry['cache'])==entry['cache_sha256']
  with np.load(entry['cache']) as raw:condition=torch.from_numpy(raw['condition'].copy())
  gate=measured_gate(condition,PROFILE);mask=records[identity]['supervision_mask'].bool()
  eligible=int(((gate>0)&mask).sum())
  if eligible and (gate==0).any():eligibility.append((eligible,identity))
 assert eligibility,'No new suffix can exercise both positive-gradient and zero-gate CUDA checks'
 gate_identity='r04_A_291204100'
 assert gate_identity in {identity for count,identity in eligibility},'The actual formerlyzero-gate source must become supervised after reacquisition'
 ordered_ids=[gate_identity]+[i for i in actual_ids if i!=gate_identity]
 del records
 for role,h,k in [('A',24,6),('B',12,3)]:
  parent=Path(chosen[role]['backend']);saved=torch.load(parent,map_location='cpu',weights_only=False)
  assert sha256(parent)==chosen[role]['backend_sha256'] and saved['configuration'].get('sensor_geometry') is None
  front=Path(saved['configuration']['base_checkpoint']);front_sha=saved['configuration']['base_sha256'];assert sha256(front)==front_sha
  root=ROOT/f'history_local_r04_{role}_e60_attempt01';root.mkdir(exist_ok=False)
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
   trained_estimator_extension=sensor['estimator_extension'],reuse_nominal_root=str(ROOT/f'local_feedback_r04_{role}_e60_attempt01'/role/'backend'/role),sensor=sensor,adapter=PROFILE,learning_rate=1e-4,data_sha256=sha256(source/role/'state_data/data.json'),
   actual_new_ids=ordered_ids,actual_gate_identity=gate_identity,
   gate_identity_selection='Actual R04 source with401 legal labels and original keypoint gate108 positive labels, center gate340 positive labels; complete595frame GPU initial/update/serial-cache gate; population and formal budgets unchanged',gate_eligible_candidates=eligibility,
   evidence=str(ROOT/'correction_round04_attempt01/audit_v1/summary.json'),evidence_sha256=sha256(ROOT/'correction_round04_attempt01/audit_v1/summary.json'),
   rationale='Read-only recorded expert recurrence and fixed ridge6-validation history diagnostics support testing observed temporal geometry; same repaired geometry, same110 data, same original frozen parents and60pass training; current geometry plus actual lag1/6/12 geometry history with presence flags; the center gate remains unchanged',
   selection='Fixed comparison_epoch_60.pt, no validation selection; both opened8-family development cohorts then evidence-led decision',
   scope='Same110 training and6 validation, same original frozen parents, initialization,60passes,nominal and normalization; same reinitializing current-sensor geometry; same center-distance gate; add fixed causal lag1/6/12 geometry and presence flags to the local head, zero-init new input columns and preserve common initialization. Exact frozen-state reuse is training execution optimization, GPU equality checked. Mandatory checkpoint-bound estimator extension at inference.',
   gate='Estimated object-center-to-estimated-current-goal-center distance: full<=60mm, zero>=80mm, linear between; zero when lost or stale>4ticks. Not native success or privileged stage.',
   exposure='Total legal-tick ledger and separate gate-positive gradient-eligible ledger required; zero-gate labels do not count as adapter exposure',
   formal_frontend_updates=0,formal_inherited_backend_updates=0,final_test_opened=False,expert_at_inference=False))
  stages=[dict(entry='backend_prepare',args=['--root',str(root),'--role',role,'--epochs','60','--continue-rear','--planning-stride',str(k),'--frozen-visual-io-json',str(root/'frozen_visual_io.json')]),
   dict(entry='ab_reinitialized_local',args=['configure','--root',str(root),'--role',role]),
   dict(entry='ab_reinitialized_local',args=['reuse','--root',str(root),'--role',role]),
   dict(entry='ab_local_feedback',args=['gate','--root',str(root),'--role',role]),
   dict(entry='backend_train',args=['--job','state','--root',str(root/role/'backend'/role),'--output',str(root/role/'backend'/role/'training')])]
  job=PROJECT/'configs/experiments/ab_next_stage_20261203'/f'{root.name}.json'
  atomic_json(job,dict(version='tight_project_job_v1',operation='train',resource_root=str(root),stages=stages));jobs.append(dict(role=role,root=str(root),job=str(job)))
 atomic_json(ROOT/'history_local_r04_jobs_attempt01.json',jobs);print(json.dumps(jobs))
if __name__=='__main__':prepare()
