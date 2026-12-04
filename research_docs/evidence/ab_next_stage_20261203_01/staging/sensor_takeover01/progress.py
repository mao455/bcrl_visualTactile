import json,time
from pathlib import Path
from tools.ab_next_stage import ROOT,read
from visuotactile.training_resources import atomic_json
parent=ROOT/'sensor_takeover01_attempt01';tracking=read(parent/'transition.json');rows=[]
for attempt in tracking['attempts']:
 root=Path(attempt['root']);plan=read(root/'plan.json');closed=[];active=[]
 for spec in plan['specs']:
  p=root/spec['identity']
  if (p/'result.json').exists():
   r=read(p/'result.json');closed.append(dict(identity=spec['identity'],legal=r.get('legal'),complete=r.get('software_complete'),success=r.get('success'),steps=r.get('steps'),switched=r.get('dagger',{}).get('takeover_triggered'),expert_rescue=r.get('dagger',{}).get('expert_takeover_success'),unassisted_success=r.get('dagger',{}).get('student_autonomous_success'),valid_expert_ticks=r.get('dagger',{}).get('expert_valid_ticks',0)))
  elif p.exists():
   active.append(dict(identity=spec['identity'],progress=read(p/'progress.json') if (p/'progress.json').exists() else None,sensor_progress=read(p/'estimate_progress.json') if (p/'estimate_progress.json').exists() else None))
 rows.append(dict(role=attempt['role'],attempt=attempt['attempt'],exit_code=attempt.get('exit_code'),initialized=(root/'initialization.json').exists(),closed=closed,active=active,pending=8-len(closed)-len(active),elapsed_s=time.time()-attempt['started_utc']))
value=dict(utc=time.time(),finished='finished_utc' in tracking,rows=rows,scope='Training collection progress; pending is not a final unknown; reported teacher success is not A/B autonomous performance')
atomic_json(ROOT/'sensor_takeover01_live_progress.json',value)
print(json.dumps([dict(role=r['role'],attempt=r['attempt'],exit_code=r['exit_code'],initialized=r['initialized'],closed=len(r['closed']),rescues=sum(bool(c['expert_rescue']) for c in r['closed']),active=r['active']) for r in rows]))
