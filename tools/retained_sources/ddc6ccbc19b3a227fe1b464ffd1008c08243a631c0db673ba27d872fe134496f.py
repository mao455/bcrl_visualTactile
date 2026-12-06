import json,time
from pathlib import Path
ROOT=Path('outputs/visuotactile/run/tight_paired_dagger_20261122_01')
def read(p):return json.loads(p.read_text())
parts=[time.strftime('%m-%d %H:%M:%S')]
status=read(ROOT/'cycle_status.json');parts.append('流程 '+str(status['stage']))
watch=Path('outputs/diagnostics/tight_paired_dagger_20261122_01/resource_watch_v4_status.json')
if watch.exists():
 row=read(watch)
 if row.get('paused'):parts.append('计算让行 '+str(row.get('reason')))
for scope,label in [('common180_parents','父本'),('learning','本轮')]:
 if scope=='common180_parents' and (ROOT/'actual_parent_ages.json').exists():continue
 for role in 'AB':
  for sub,component in [('training','DP'),(f'backend/{role}/training','后端')]:
   p=ROOT/scope/role/sub/'progress.json'
   if p.exists():
    row=read(p)
    selected=p.parent/'selected.json'
    if selected.exists() and (p.parent/"deployment.json").exists():row=read(selected)
    parts.append(f"{label}{role} {component} epoch{row.get('epoch','?')}/60 update{row.get('updates',row.get('update','?'))}")
for name in ('parent_queue_result.json','cycle_failure.json'):
 p=ROOT/name
 if p.exists():
  row=read(p)
  if row.get('error') or row.get('returncode',0):parts.append(name+' '+str(row.get('error',row)))
# Read-only finite-stage counts; partial/atomic file writes never stop status output.
try:
 collection=ROOT/'collection'
 results=collection/'results.json';assignments=collection/'paired_queue_assignments.json'
 if results.exists() or assignments.exists():
  rows=read(results) if results.exists() else [dict(result=read(p)) for p in collection.glob('*/result.json')];assigned=read(assignments) if assignments.exists() else []
  complete=sum(bool(x.get('result',{}).get('software_complete')) for x in rows)
  parts.append(f'采集结束记录{len(rows)}/96（软件完成{complete}）；已分配{len(assigned)}/96')
 for cohort,label in [('development','开发'),('test','独立终测')]:
  directory=ROOT/'evaluation'/cohort;registration=directory/'registration.json'
  if registration.exists():
   denominator=4*read(registration)['n'];rows=[]
   for wave in sorted(directory.glob('wave*')):
    path=wave/'results.json'
    if path.exists():rows.extend(read(path))
   parts.append(f'{label}结束记录{len(rows)}/{denominator}')
except (OSError,ValueError,KeyError,TypeError) as error:
 parts.append('阶段计数暂不可读 '+type(error).__name__)
print('；'.join(parts))
