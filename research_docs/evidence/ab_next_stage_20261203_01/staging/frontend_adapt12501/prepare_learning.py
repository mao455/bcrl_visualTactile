"""Register a finite center-distance-gated adapter after matched evaluation closes."""
import json,time
from pathlib import Path
import torch
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.sensor_feedback import profile
from visuotactile.local_feedback_adapter import CENTER_PROFILE as PROFILE
from visuotactile.offline_planning import matched_profile
from visuotactile.frozen_visual_io import mapped_profile

def prepare():
 source_root=ROOT/'sensor_takeover01_attempt01/learning_data_attempt01'
 assert read(source_root/'project_exit.json')['children_reaped'] and read(source_root/'project_complete.json')['stages']==3
 assert read(ROOT/'frontend_adapt12501_learning_decision.json')['proceed']
 assert read(ROOT/'frozen_feature_training01_local_audit_v1/summary.json')['complete']
 assert read(ROOT/'frozen_feature_training01_source_installation.json')['installed']
 source=source_root
 sensor=profile(ROOT/'sensor_geometry_sensor_takeover01_v1');chosen=read(ROOT/'correction_selection.json');jobs=[]
 actual_ids=read(source/'A/state_data/data.json')['aggregation']['new_training_ids']
 import numpy as np
 from visuotactile.native_data import visual_records
 from visuotactile.local_feedback_adapter import measured_gate
 records=visual_records(source/'A/state_data',actual_ids,'G00',device='cpu')
 geometry={r['identity']:r for r in read(ROOT/'sensor_geometry_sensor_takeover01_v1/complete.json')['episodes']}
 eligibility=[]
 for identity in actual_ids:
  entry=geometry[identity];assert sha256(entry['cache'])==entry['cache_sha256']
  with np.load(entry['cache']) as raw:condition=torch.from_numpy(raw['condition'].copy())
  gate=measured_gate(condition,PROFILE);mask=records[identity]['supervision_mask'].bool()
  eligible=int(((gate>0)&mask).sum())
  if eligible and (gate==0).any():eligibility.append((eligible,identity))
 assert eligibility,'No new suffix can exercise both positive-gradient and zero-gate CUDA checks'
 gate_identity=max(eligibility)[1]
 ordered_ids=[gate_identity]+[i for i in actual_ids if i!=gate_identity]
 del records
 data=read(source/'A/state_data/data.json');raw=torch.load(source/'A/state_data/numeric.pt',map_location='cpu',weights_only=False)
 ids=data['splits']['train'];masks={i:raw['records'][i]['supervision_mask'].bool() for i in ids};generator=torch.Generator().manual_seed(2026111404);predicted_updates=0
 for epoch in range(60):
  order=[ids[i] for i in torch.randperm(len(ids),generator=generator).tolist()]
  for offset in range(0,len(order),4):
   selected=order[offset:offset+4];length=max(len(masks[i]) for i in selected);mass=0
   for first in range(0,length,32):
    stop=min(first+32,length);mass+=sum(int(masks[i][first:stop].sum()) for i in selected)
    if mass and (mass>=128 or stop==length):predicted_updates+=1;mass=0
   assert mass==0
 gate_population=0
 for identity in ids:
  with np.load(geometry[identity]['cache']) as values:condition=torch.from_numpy(values['condition'].copy())
  gate_population+=int(((measured_gate(condition,PROFILE)>0)&masks[identity]).sum())
 admitted=read(ROOT/'sensor_takeover01_attempt01/summary.json')
 assert len(ids)==118+admitted['admitted_corrections']
 total_legal=sum(int(m.sum()) for m in masks.values());assert total_legal==24983+admitted['admitted_ticks']
 for role,h,k in [('A',24,6),('B',12,3)]:
  parent=Path(chosen[role]['backend']);saved=torch.load(parent,map_location='cpu',weights_only=False)
  assert sha256(parent)==chosen[role]['backend_sha256'] and saved['configuration'].get('sensor_geometry') is None
  front=Path(saved['configuration']['base_checkpoint']);front_sha=saved['configuration']['base_sha256'];assert sha256(front)==front_sha
  root=ROOT/f'frontend_adapt12501_local_{role}_e60_attempt01';root.mkdir(exist_ok=False)
  session=read(ROOT/'session.json');session.update(resource_root=str(root),owned_worker_roots=[str(root)],planning_hz=60/k)
  atomic_json(root/'session.json',session)
  for name in ['metadata.json','gate.json']:(root/name).symlink_to(source/name)
  for r in 'AB':
   dest=root/r;dest.mkdir();atomic_json(dest/'session.json',session)
   (dest/'shared_resources.json').symlink_to(root/'shared_resources.json')
   for name in ['state_data','cache_index.json']:(dest/name).symlink_to(source/r/name,target_is_directory=name=='state_data')
  dest=root/role
  prior=read(source/role/'continuation.json')
  assert prior['sha256']==front_sha and prior['previous_backend_sha256']==sha256(parent)
  assert sha256(source/role/'state_data/statistics.pt')==prior['statistics_sha256']
  prior.update(initialization='Continue original full frontend EMA for fixed8passes on same125pool; new optimizer/EMA; original affine and causal history retained')
  atomic_json(dest/'continuation.json',prior)
  from visuotactile.trajectory_training import profile as batch_profile,budget
  atomic_json(root/'full_trajectory_batch.json',dict(profile=batch_profile(),roles={role:dict(**budget(len(ids),8),data_sha256=sha256(source/role/'state_data/data.json'),episode_multiplicities={i:1 for i in ids})}))
  atomic_json(root/'training_milestones.json',[8])
  if h==12:
   from visuotactile.horizon12 import continuation_profile
   atomic_json(root/'horizon12.json',continuation_profile())
  atomic_json(root/'matched_offline_planning.json',matched_profile(16,h,k))
  atomic_json(root/'frozen_visual_io.json',mapped_profile())
  atomic_json(root/'cuda_allocator_policy.json',dict(version='reclaim_unused_on_low_headroom_v1'))
  atomic_json(root/'registration.json',dict(utc=time.time(),role=role,H=h,K=k,ddim=16,epochs=60,
   frontend=str(root/role/'training/milestone_epoch_8.pt'),frontend_sha256=None,source_frontend=str(front),source_frontend_sha256=front_sha,frontend_epochs=8,frontend_planned_updates=504,frontend_learning_rate=3e-5,parent_backend=str(parent),parent_backend_sha256=sha256(parent),
   parent_selection='Earlier complete development A matchedH24 2/8 and B genuineH12 3/8; preserve their complete inherited policies',
   trained_estimator_extension=sensor['estimator_extension'],nominal_policy='Recompute every source from newly trained frontend; no old nominal reuse',sensor=sensor,adapter=PROFILE,learning_rate=1e-4,data_sha256=sha256(source/role/'state_data/data.json'),
   actual_new_ids=ordered_ids,actual_gate_identity=gate_identity,predicted_updates=predicted_updates,expected_legal_population=total_legal,expected_gradient_eligible_population=gate_population,
   gate_identity_selection='Largest eligible new actual sensor-teacher suffix, deterministic identity tie-break; center positive and zero gate CUDA checks',gate_eligible_candidates=eligibility,
   evidence=str(ROOT/'frontend_adapt12501_learning_decision.json'),evidence_sha256=sha256(ROOT/'frontend_adapt12501_learning_decision.json'),
   rationale=read(ROOT/'frontend_adapt12501_learning_decision.json')['rationale'],
   frozen_feature_cache=read(ROOT/'frontend_adapt12501_learning_decision.json')['frozen_feature_cache'],
   training_selection='Fixed new frontend milestone8/504updates,131new matching nominal histories; inherited rear frozen and common localMLP initialization60passes/10852updates on same125train6validation,unitweight. Frozen197inputcache only during local learning.',
   selection='Fixed frontend milestone_epoch_8.pt then newly matched nominal and local comparison_epoch_60.pt;125train6validation;504frontupdates/10852localupdates;unitweight;no validation selection',
   scope='Same125training/6validation and actual masks. Frontend continues original EMA for8passes; new matching nominal generated for all131sources. Inherited rear tensors stay frozen; common localMLP initialization,60passes,unitweights,affines,repaired estimator,DDIM16,H/K/executor remain. Compare with same125unitweight cached-local control; frontend adaptation and matched downstream learning form one complete-policy change, not isolated planner causality.',
   gate='Estimated center-distance full<=60mm, zero>=80mm, linear between; current lost/stale rules retained; no expert or truth at deployment.',
   exposure='Registered actual executed labels, each60distinct updates; gate-positive ledger separately registered; eligibility is not proof of individual nonzero gradient',
   planned_frontend_updates=504,formal_inherited_backend_updates=0,final_test_opened=False,expert_at_inference=False))
  stages=[dict(entry='frontend',args=['--root',str(root),'--role',role,'--epochs','8','--full-trajectory-batch']),
   dict(entry='ab_correction_finalize',args=['finalize','--root',str(root),'--role',role,'--epochs','8']),
   dict(entry='backend_prepare',args=['--root',str(root),'--role',role,'--epochs','60','--continue-rear','--planning-stride',str(k),'--frozen-visual-io-json',str(root/'frozen_visual_io.json')]),
   dict(entry='ab_frozen_feature_training',args=['configure','--root',str(root),'--role',role]),
   dict(entry='backend_cache',args=['--root',str(root/role/'backend')]),
   dict(entry='ab_local_feedback',args=['gate','--root',str(root),'--role',role]),
   dict(entry='backend_train',args=['--job','state','--root',str(root/role/'backend'/role),'--output',str(root/role/'backend'/role/'training')])]
  job=PROJECT/'configs/experiments/ab_next_stage_20261203'/f'{root.name}.json'
  atomic_json(job,dict(version='tight_project_job_v1',operation='train',resource_root=str(root),stages=stages));jobs.append(dict(role=role,root=str(root),job=str(job)))
 atomic_json(ROOT/'frontend_adapt12501_local_jobs_attempt01.json',jobs);print(json.dumps(jobs))
if __name__=='__main__':prepare()
