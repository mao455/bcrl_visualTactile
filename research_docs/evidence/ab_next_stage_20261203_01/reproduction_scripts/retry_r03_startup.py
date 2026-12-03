import json,time
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
parent=ROOT/'correction_round03_attempt01';prior=sorted(parent.glob('collect_A_attempt*'))
assert 1<=len(prior)<3
for old in prior:
 assert read(old/'project_exit.json')['children_reaped']
 d=read(old/'startup_timeout_decision.json');assert d['student_actions']==0 and d['admitted_episodes']==0 and d['retry_eligible']
 assert not list(old.glob('r03_*'))
old=prior[-1];out=parent/f'collect_A_attempt{len(prior)+1:02d}';out.mkdir(exist_ok=False)
plan=read(old/'plan.json')
for path,digest in plan['source_sha256'].items():assert sha256(path)==digest,path
session=read(old/'session.json');session.update(resource_root=str(out),owned_worker_roots=[str(out)])
atomic_json(out/'session.json',session)
plan.update(resource_root=str(out),source_session_sha256=sha256(out/'session.json'),utc=time.time(),technical_retry=dict(attempt=len(prior)+1,prior_attempts=[str(x) for x in prior],max_attempts=3,prior_plan_sha256=sha256(old/'plan.json'),student_actions_before=0))
atomic_json(out/'plan.json',plan)
job=PROJECT/'configs/experiments/ab_next_stage_20261203'/f'correction_r03_A_attempt{len(prior)+1:02d}.json'
atomic_json(job,dict(version='tight_project_job_v1',operation='dagger',resource_root=str(out),stages=[dict(entry='dagger',args=['--output',str(out)])]))
print(json.dumps(dict(job=str(job),root=str(out))))
