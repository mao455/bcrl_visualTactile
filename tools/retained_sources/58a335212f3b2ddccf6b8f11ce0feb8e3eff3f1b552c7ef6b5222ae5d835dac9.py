from pathlib import Path
import collections,time,json
from visuotactile.vitac_data import read_json
from visuotactile.training_resources import atomic_json
r=Path(__file__).resolve().parent
assert (r/'pipeline_exit.json').exists()
owners=[];intervals=[]
for o in sorted((r/'owners').iterdir()):
 if not o.is_dir():continue
 start=read_json(o/'project_job_started.json');end=read_json(o/'project_exit.json');monitor=read_json(o/'monitor_exit.json')
 assert end['children_reaped'];intervals.append((start['utc'],end['utc']))
 owners.append(dict(owner=o.name,pid=start['pid'],start_utc=start['utc'],end_utc=end['utc'],children_reaped=end['children_reaped'],monitor_pid=monitor['pid'],monitor_end_utc=monitor['ended']))
workers=[]
for p in sorted(r.rglob('worker_owner.json')):
 o=read_json(p);e=read_json(p.with_name('worker_exit.json'));assert e['pid']==o['pid'] and e['children_reaped']
 workers.append(dict(path=str(p.parent),**o,exit=e))
starts=[x['started_utc'] for x in workers]+[x[0] for x in intervals]
ends=[x['exit']['utc'] for x in workers]+[x[1] for x in intervals]
merged=[]
for a,b in sorted(intervals):
 if merged and a<=merged[-1][1]:merged[-1]=(merged[-1][0],max(b,merged[-1][1]))
 else:merged.append((a,b))
reasons=collections.Counter(x['exit'].get('reason') or 'normal' for x in workers)
progress=read_json(r/'final32/progress.json');attempts={}
for a in progress['attempts']:attempts[a['family']]=a['opportunity_attempts']
assert len(attempts)==32 and all(1<=n<=3 for a in attempts.values() for n in a.values())
atomic_json(r/'closure_audit.json',dict(passed=True,utc=time.time(),owners=owners,workers=workers,worker_attempts=len(workers),worker_exit_reasons=dict(reasons),final_worker_attempts=len(progress['attempts']),final_opportunity_attempts=attempts,final_attempt_count_distribution=dict(collections.Counter(n for a in attempts.values() for n in a.values())),scientific_wall_start_utc=min(starts),scientific_wall_end_utc=max(ends),scientific_wall_h=(max(ends)-min(starts))/3600,formal_owner_union_h=sum(b-a for a,b in merged)/3600,formal_owner_intervals=merged,scope='Scientific wall spans actual expert positive control, development, training and final physics including waiting and failed startup; formal owner union is three tools.tight_project owner intervals, not GPU hours. Preliminary import failure, branch restoration, audit/cleanup/publication time excluded. All worker and finite owner exits have receipts; read-only status watcher end is checked separately at finalization.'))
print('closure',len(workers),'worker receipts',dict(reasons))
