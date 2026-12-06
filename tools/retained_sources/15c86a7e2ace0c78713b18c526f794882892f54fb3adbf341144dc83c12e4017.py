"""Close the preregistered new92 versus old87 autonomous comparison."""
import csv,json,time
from pathlib import Path
from tools.ab_next_stage import ROOT,read
from tools.ab_next_report import compare_initial
from visuotactile.vitac_report import paired_interval
from visuotactile.training_resources import atomic_json
transition=read(ROOT/'frozen_rear_eval_transition.json');assert transition.get('finished_utc')
rows={v:list(csv.DictReader((ROOT/f'r03_frozen_{v}_audit_v2/episodes.csv').open())) for v in ['new','old']}
summaries=[];initial=[];intervals=[]
for role in 'AB':
 new=sorted([r for r in rows['new'] if r['role']==role],key=lambda r:int(r['seed']))
 old=sorted([r for r in rows['old'] if r['role']==role],key=lambda r:int(r['seed']))
 assert len(new)==len(old)==8
 candidate=[];reference=[]
 for n,o in zip(new,old):
  assert n['seed']==o['seed']
  if all(r['software_complete']=='True' and r['legal']=='True' for r in [n,o]):
   candidate.append(n['success']=='True');reference.append(o['success']=='True')
   initial.append(dict(role=role,seed=int(n['seed']),**compare_initial(Path(n['path']),Path(o['path']))))
 summaries.append(dict(role=role,new_successes=[int(r['seed']) for r in new if r['success']=='True'],old_successes=[int(r['seed']) for r in old if r['success']=='True'],paired_new_minus_old=paired_interval(candidate,reference)))
for row in transition['attempts']:
 root=Path(row['root']);exit=read(root/'project_exit.json');assert exit['children_reaped']
 intervals.append([read(root/'project_job_started.json')['utc'],exit['utc']])
merged=[]
for start,end in sorted(intervals):
 if merged and start<=merged[-1][1]:merged[-1][1]=max(end,merged[-1][1])
 else:merged.append([start,end])
result=dict(utc=time.time(),complete=True,summaries=summaries,initial_pairs=initial,
 initial_exact=sum(r['exact'] for r in initial),initial_within_1e5=sum(r['within_1e5'] for r in initial),
 owner_intervals=intervals,owner_union_s=sum(b-a for a,b in merged),all_attempts_reaped=True,
 evaluation_arms=32,worker_attempts=len(transition['attempts']),
 technical_constructor_attempts=sum(row['exit_code']!=0 for row in transition['attempts']),
 scope='New92 versus old87 rear learning; same frozen role frontend and1979 updates; unequal tick exposure. Observable initial agreement is not hidden-state replay.',
 final_test_opened=False)
atomic_json(ROOT/'frozen_rear_comparison.json',result);print(json.dumps(result))
