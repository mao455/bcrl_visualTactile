from pathlib import Path
import json,time,os
from visuotactile.training_resources import atomic_json
r=Path('outputs/visuotactile/run/vitacformer_readout_20261129_01').resolve()
assert (r/'pipeline_complete.json').exists()
active=[]
for p in Path('/proc').iterdir():
 if not p.name.isdigit() or int(p.name)==os.getpid():continue
 try:args=p.joinpath('cmdline').read_bytes().decode(errors='replace').split('\0')
 except (FileNotFoundError,PermissionError,ProcessLookupError):continue
 if args and 'python' in Path(args[0]).name and any(a.startswith(str(r)) for a in args[1:]):
  active.append(dict(pid=int(p.name),args=args))
assert not active,active
owners=[];intervals=[];missing_monitor=[]
for p in sorted((r/'owners').iterdir()):
 def read(name):
  q=p/name;return json.loads(q.read_text()) if q.exists() else None
 started=read('project_job_started.json');ended=read('project_exit.json')
 status=dict(owner=p.name,project_started=started,project_exit=ended,project_complete=read('project_complete.json'),project_failure=read('project_failure.json'),monitor_exit=read('monitor_exit.json'))
 if started and ended:
  a,b=started['utc'],ended['utc'];assert b>=a;intervals.append((a,b))
 if started and status['monitor_exit'] is None:missing_monitor.append(p.name)
 owners.append(status)
assert intervals
merged=[]
for a,b in sorted(intervals):
 if merged and a<=merged[-1][1]:merged[-1][1]=max(merged[-1][1],b)
 else:merged.append([a,b])
workers=[]
for p in sorted(r.glob('**/worker_owner.json')):
 d=json.loads(p.read_text());exit_file=p.with_name('worker_exit.json');interrupted=p.with_name('interrupted_worker_absence.json')
 workers.append(dict(path=str(p),pid=d['pid'],started_utc=d['started_utc'],exit_receipt=json.loads(exit_file.read_text()) if exit_file.exists() else None,interrupted_absence_receipt=json.loads(interrupted.read_text()) if interrupted.exists() else None))
first=min(a for a,b in intervals);last=max(b for a,b in intervals)
atomic_json(r/'closure_audit.json',dict(utc_checked=time.time(),active_owned_processes=active,owner_count=sum(x['project_started'] is not None for x in owners),owners=owners,certified_owner_intervals=merged,owner_union_h=sum(b-a for a,b in merged)/3600,scientific_started_utc=first,scientific_ended_utc=last,scientific_wall_h=(last-first)/3600,workers=workers,worker_attempts=len(workers),missing_historical_monitor_exit_receipts=missing_monitor,scope='Current absence checked by exact canonical-root Python arguments after pipeline completion. Owner intervals use actual project start/exit receipts only; include waits/failures, not GPU hours. Missing historical monitor exit times are not fabricated. Interrupted development worker absence has a separate receipt.'))
print('Owners',len(intervals),'workers',len(workers),'wall h',(last-first)/3600,'union h',sum(b-a for a,b in merged)/3600,'missing historical monitor exit',missing_monitor)
