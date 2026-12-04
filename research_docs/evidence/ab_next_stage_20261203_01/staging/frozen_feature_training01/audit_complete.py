"""Freeze identities and actual scientific age of both completed local learners."""
import json,time
from pathlib import Path
from tools.ab_next_stage import ROOT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
rows=[];intervals=[]
for role in 'AB':
 root=ROOT/f'frozen_feature_training01_local_{role}_e60_attempt01';reg=read(root/'registration.json');rear=root/role/'backend'/role
 assert read(root/'project_exit.json')['children_reaped'] and read(root/'project_complete.json')['stages']==5
 a=read(ROOT/f'frozen_feature_training01_local_{role}_final_audit.json');assert a['final'] and a['inherited_full_state_exact']
 checkpoint=rear/'training/comparison_epoch_60.pt';assert sha256(checkpoint)==a['checkpoint_sha256']
 assert sha256(reg['frontend'])==reg['frontend_sha256']
 done=read(rear/'training/finished.json');assert done['updates']==a['updates']
 intervals.append([read(root/'project_job_started.json')['utc'],read(root/'project_exit.json')['utc']])
 rows.append(dict(role=role,H=reg['H'],K=reg['K'],frontend=reg['frontend'],frontend_sha256=reg['frontend_sha256'],
  backend=str(checkpoint),backend_sha256=sha256(checkpoint),parent_backend=reg['parent_backend'],parent_backend_sha256=reg['parent_backend_sha256'],
  actual_adapter_updates=a['updates'],actual_frontend_updates=0,actual_inherited_rear_updates=0,
  legal_tick_population=a['legal_tick_population'],gradient_eligible_population=a['gradient_eligible_population'],
  eligible_minimum_distinct_updates=a['gradient_eligible_minimum_updates'],eligible_maximum_distinct_updates=a['gradient_eligible_maximum_updates'],
  total_supervised_ticks=a['supervised_ticks'],history_ticks=a['control_ticks'],
  zero_gradient_optimizer_updates=a['zero_gradient_optimizer_updates'],positive_gradient_optimizer_updates=a['positive_gradient_optimizer_updates'],
  inherited_full_state_exact=True,optimizer_state_only_six_adapter_parameters=True,
  training_wall_s=done['wall_s'],nominal_index_sha256=sha256(rear/'nominal/index.json'),
  frozen_feature_receipt_sha256=a['frozen_feature_receipt_sha256'],
  frozen_feature_build_s=a['frozen_feature_build_s'],frozen_feature_bytes=a['frozen_feature_bytes'],
  cache_train_sources=a['cache_train_sources'],cache_frames=a['cache_frames'],
  cache_validation_sources=0,deployment_uses_cache=False,
  actual_new_cuda_gate=read(root/'local_feedback_gate.json')['actual_new_identity']))
merged=[]
for start,end in sorted(intervals):
 if merged and start<=merged[-1][1]:merged[-1][1]=max(end,merged[-1][1])
 else:merged.append([start,end])
result=dict(complete=True,utc=time.time(),rows=rows,owner_union_s=sum(b-a for a,b in merged),owner_intervals=intervals,
 all_learning_owners_reaped=True,final_test_opened=False,
 timing_scope='Owner union includes matching caches, setup, actual CUDA gate, validation and waiting; not GPU hours',
 exposure_scope='Positive measured gate and legal teacher label only; eligibility does not prove an individually nonzero label gradient. Zero-gate data is separately retained in the full legal-tick ledger.')
reference=read(ROOT/'sensor_takeover01_local_training_complete.json')
assert reference['complete'] and reference['all_learning_owners_reaped']
for row,old in zip(rows,reference['rows']):
 for key in ['role','H','K','frontend_sha256','parent_backend_sha256','actual_adapter_updates',
             'legal_tick_population','gradient_eligible_population','total_supervised_ticks','history_ticks']:
  assert row[key]==old[key],key
result['whole_run_timing_comparison']=dict(reference=str(ROOT/'sensor_takeover01_local_training_complete.json'),
 reference_sha256=sha256(ROOT/'sensor_takeover01_local_training_complete.json'),
 reference_owner_union_s=reference['owner_union_s'],cache_owner_union_s=result['owner_union_s'],
 observed_ratio=reference['owner_union_s']/result['owner_union_s'],
 scope='Same two-role finite workload, completed on different shared-machine intervals. Includes setup/cache build/gates/validation/saving/waiting; descriptive whole-run ratio, not an isolated GPU speedup or autonomous improvement.')
atomic_json(ROOT/'frozen_feature_training01_local_training_complete.json',result);print(json.dumps(result))
