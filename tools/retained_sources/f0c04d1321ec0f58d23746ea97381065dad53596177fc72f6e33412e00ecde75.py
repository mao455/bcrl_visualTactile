"""Read-only live census; pending opportunities are never counted as complete."""
import json,time
from pathlib import Path
from tools.ab_next_stage import ROOT,read
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import episode_metrics
out=[]
for a in read(ROOT/'sensor_teacher01_local_eval_transition01.json')['attempts']:
 root=Path(a['root']);progress=read(root/'batch_progress.json') if (root/'batch_progress.json').exists() else None;rows=[]
 for c in read(root/'plan.json')['cases']:
  p=root/c['name'];f=p/'result.json'
  if not f.exists():continue
  v=read(f);row=dict(seed=c['spec']['seed'],legal=bool(v.get('legal')),software_complete=bool(v.get('software_complete')),success=bool(v.get('success')))
  if row['software_complete'] and row['legal']:
   metrics=episode_metrics(p);row.update({s:metrics[s] for s in ['held12','held_near_hole60','first_native15mm_gate','native_cumulative10_first_subgoal']})
  rows.append(row)
 value=dict(role=a['role'],attempt=a['attempt'],exit_code=a.get('exit_code'),progress=progress,closed=len(rows),closed_success=sum(x['success'] for x in rows),rows=rows)
 out.append(value)
atomic_json(ROOT/'sensor_teacher01_live_progress.json',dict(utc=time.time(),attempts=out,scope='Live incomplete monitoring only, no model selection, pending not final unknown'))
print(json.dumps([{k:v for k,v in x.items() if k!='rows'} for x in out]))
