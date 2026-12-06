import json,time
from pathlib import Path
ROOT=Path('outputs/visuotactile/run/tight_paired_dagger_20261122_01')
for rel in ('parent_queue.json','cycle_status.json','owners/parent_train/project_status.json','parent_queue_result.json','cycle_failure.json'):
 p=ROOT/rel
 if p.exists():
  row=json.loads(p.read_text());print(rel,{k:v for k,v in row.items() if k in ('stage','pid','utc','returncode','error','ready','external_test_pids')})
for scope in ('common180_parents','learning'):
 for role in 'AB':
  for sub in ('training',f'backend/{role}/training'):
   p=ROOT/scope/role/sub/'progress.json'
   if p.exists():
    row=json.loads(p.read_text());print(str(p.relative_to(ROOT)),{k:v for k,v in row.items() if k in ('epoch','updates','update','batch_index','group_index','elapsed_s','seconds','loss','selection','status')})
    log=p.parent/('learning.jsonl' if sub=='training' else 'loss.jsonl')
    if log.exists() and log.stat().st_size:
     with log.open('rb') as f:
      f.seek(max(0,log.stat().st_size-4*1024**2));lines=f.read().splitlines()
     try:
      row=json.loads(lines[-1]);print('last_committed',{k:v for k,v in row.items() if k in ('epoch','updates','update','batch_index','group_index','loss','selection','seconds')})
     except (ValueError,IndexError):pass
print('UTC_epoch',time.time())
