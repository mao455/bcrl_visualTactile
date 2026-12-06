"""Freeze identities and actual scientific age of both completed local learners."""
import json,time
from pathlib import Path
from tools.ab_next_stage import ROOT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
rows=[];intervals=[]
for role in 'AB':
 root=ROOT/f'shadow_prefix_r04_{role}_u9311_attempt01';reg=read(root/'registration.json');rear=root/role/'backend'/role
 assert read(root/'project_exit.json')['children_reaped'] and read(root/'project_complete.json')['stages']==5
 a=read(ROOT/f'shadow_prefix_r04_{role}_final_audit.json');assert a['final'] and a['inherited_full_state_exact']
 checkpoint=rear/'training/last.pt';assert sha256(checkpoint)==a['checkpoint_sha256']
 assert sha256(reg['frontend'])==reg['frontend_sha256']
 done=read(rear/'training/finished.json');assert done['updates']==a['updates']
 intervals.append([read(root/'project_job_started.json')['utc'],read(root/'project_exit.json')['utc']])
 rows.append(dict(role=role,H=reg['H'],K=reg['K'],frontend=reg['frontend'],frontend_sha256=reg['frontend_sha256'],
  backend=str(checkpoint),backend_sha256=sha256(checkpoint),parent_backend=reg['parent_backend'],parent_backend_sha256=reg['parent_backend_sha256'],
  actual_adapter_updates=a['updates'],actual_frontend_updates=0,actual_inherited_rear_updates=0,
  legal_tick_population=a['legal_tick_population'],total_supervised_tick_population=a['total_supervised_tick_population'],unexecuted_suggestion_population=a['unexecuted_suggestion_population'],supervision_populations=a['supervision_populations'],gradient_eligible_population=a['gradient_eligible_population'],
  eligible_minimum_distinct_updates=a['gradient_eligible_minimum_updates'],eligible_maximum_distinct_updates=a['gradient_eligible_maximum_updates'],
  total_supervised_ticks=a['supervised_ticks'],history_ticks=a['control_ticks'],
  zero_gradient_optimizer_updates=a['zero_gradient_optimizer_updates'],positive_gradient_optimizer_updates=a['positive_gradient_optimizer_updates'],
  inherited_full_state_exact=True,optimizer_state_only_six_adapter_parameters=True,
  training_wall_s=done['wall_s'],nominal_index_sha256=sha256(rear/'nominal/index.json'),
  actual_new_cuda_gate=read(root/'local_feedback_gate.json')['actual_new_identity']))
merged=[]
for start,end in sorted(intervals):
 if merged and start<=merged[-1][1]:merged[-1][1]=max(end,merged[-1][1])
 else:merged.append([start,end])
result=dict(complete=True,utc=time.time(),rows=rows,owner_union_s=sum(b-a for a,b in merged),owner_intervals=intervals,
 all_learning_owners_reaped=True,final_test_opened=False,
 timing_scope='Owner union includes matching caches, setup, actual CUDA gate, validation and waiting; not GPU hours',
 exposure_scope='Actually executed expert labels22422 and unexecuted recorded teacher suggestions1360 are separate; total23782, gatepositive17126, distinct updates58-59 versus original control60. Eligibility does not prove individual nonzero gradient. Same9311optimizer updates, different label exposure.')
atomic_json(ROOT/'shadow_prefix_r04_training_complete.json',result);print(json.dumps(result))
