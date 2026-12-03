"""Read-only live progress and empirical ETA; never changes scientific jobs."""
import json,time,statistics
from pathlib import Path
from datetime import datetime,timezone,timedelta
R=Path('outputs/visuotactile/run/ab_next_stage_20261203_01');now=time.time();rows=[]
def read(p):return json.loads(p.read_text())
for role in 'AB':
 root=R/f'front_geometry_{role}_e60_attempt01';old=R/f'correction_r01_{role}_e60_recovery01';front=root/role/'training'
 status=read(root/'project_status.json');record=dict(role=role,stage=status['stage'],elapsed_s=now-read(root/'project_job_started.json')['utc'],failed=(root/'project_failure.json').exists(),complete=(root/'project_complete.json').exists())
 if record['stage']==0 and (front/'progress.json').exists():
  p=read(front/'progress.json');record.update(epoch=p['epoch'],updates=p['updates'],update_budget=2340,seconds_since_update=now-p['utc'])
  vp=front/'validation.jsonl';vals=[json.loads(x) for x in vp.read_text().splitlines()] if vp.exists() else []
  if len(vals)>2:
   delta=[b['utc']-a['utc'] for a,b in zip(vals[-6:-1],vals[-5:])] if len(vals)>5 else [b['utc']-a['utc'] for a,b in zip(vals,vals[1:])]
   rate=statistics.median(delta);last=vals[-1];remaining=max(0,(60-last['epoch'])*rate-(now-last['utc']))
   downstream=read(old/'project_exit.json')['utc']-(old/role/'training/finished.json').stat().st_mtime
   record.update(complete_epochs=len(vals),recent_epoch_seconds=rate,frontend_remaining_s=remaining,historical_cache_and_rear_s=downstream,estimated_remaining_s=remaining+downstream)
 elif record['stage']>=4:
  p=root/role/'backend'/role/'training/progress.json'
  if p.exists():record['rear_progress']=read(p)
 rows.append(record)
estimates=[r['estimated_remaining_s'] for r in rows if 'estimated_remaining_s' in r]
result=dict(utc=now,roles=rows,parallel_owners=2,estimate_scope='Current frontend epoch cadence plus previous same-data matching cache and60rear owner tail; no guarantee, excludes development/final evaluation',final_test_opened=False)
if len(estimates)==2:
 remaining=max(estimates);zone=timezone(timedelta(hours=8))
 result['expected_finish_local']=datetime.fromtimestamp(now+remaining,zone).isoformat(timespec='minutes')
 result['estimated_window_local']=[datetime.fromtimestamp(now+remaining*x,zone).isoformat(timespec='minutes') for x in [.9,1.25]]
(R/'front_geometry_eta.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
