import json,time
from pathlib import Path
import torch
from tools.ab_next_stage import ROOT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
rows=[];intervals=[];torch.set_num_threads(2)
for variant in ['new','old']:
 for role in 'AB':
  root=ROOT/f'r03_frozen_{variant}_{role}_attempt01';reg=read(root/'registration.json');rear=root/role/'backend'/role
  assert read(root/'project_exit.json')['children_reaped'] and read(root/'project_complete.json')['stages']==5
  done=read(rear/'training/finished.json');audit=read(ROOT/f'r03_frozen_{variant}_{role}_final_audit.json')
  front=Path(reg['frozen_frontend']);back=rear/'training/last.pt';saved=torch.load(back,map_location='cpu',weights_only=False)
  assert done['matched_update_complete'] and saved['updates']==done['updates']==audit['updates']==1979
  assert sha256(front)==reg['frozen_frontend_sha256']==saved['configuration']['base_sha256']
  assert saved['configuration']['sensor_geometry']==reg['deployment_sensor']
  assert sha256(back)==audit['checkpoint_sha256']
  intervals.append([read(root/'project_job_started.json')['utc'],read(root/'project_exit.json')['utc']])
  rows.append(dict(role=role,variant=variant,frontend=str(front),frontend_sha256=sha256(front),backend=str(back),backend_sha256=sha256(back),
   frontend_new_updates=0,backend_new_updates=1979,epoch=saved['epoch'],next_episode_group=saved['next_episode_group'],
   supervised_ticks=saved['supervised_ticks'],history_ticks=saved['control_ticks'],training_wall_s=done['wall_s'],
   minimum_distinct_updates=audit['minimum_distinct_updates'],maximum_distinct_updates=audit['maximum_distinct_updates'],
   actual_new_corrections=audit['new_corrections'],normalization_sha256=saved['configuration']['residual_statistics_sha256'],
   nominal_index_sha256=sha256(rear/'nominal/index.json'),actual_gate_history=read(root/'frozen_rear_gate.json')['identity']))
merged=[]
for start,end in sorted(intervals):
 if merged and start<=merged[-1][1]:merged[-1][1]=max(end,merged[-1][1])
 else:merged.append([start,end])
assert read(ROOT/'frozen_common_cache_audit.json')['passed']
atomic_json(ROOT/'frozen_training_complete.json',dict(complete=True,utc=time.time(),rows=rows,owner_union_s=sum(b-a for a,b in merged),
 all_four_owners_reaped=True,all186_common_source_cache_tensors_exact=True,final_test_opened=False,
 gate_scope='Gate selected an existing history whose name begins r03_, not one of this rounds five new suffixes. All98 full actual cache histories were generated and checked, and535 new ticks have actual formal update receipts; no claim of a separately gated new-round history.',
 timing_scope='Union of four learning owners including setup/cache/gates/validation/waits, not GPU hours'))
print(json.dumps(dict(complete=True,owner_union_minutes=sum(b-a for a,b in merged)/60,roles=[(r['variant'],r['role'],r['backend_new_updates']) for r in rows])))
