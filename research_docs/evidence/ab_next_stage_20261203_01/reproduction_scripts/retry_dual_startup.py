"""Prepare only a new technical-startup attempt, preserving all prior identities."""
import argparse,copy,time,json
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
p=argparse.ArgumentParser();p.add_argument('role',choices=['A','B']);a=p.parse_args()
prior=sorted(ROOT.glob(f'dual_geometry_eval_{a.role}_e60_attempt*'))
assert 1<=len(prior)<3
for old in prior:
 assert read(old/'project_exit.json')['children_reaped']
 decision=read(old/'startup_timeout_decision.json')
 assert decision['student_actions']==0 and decision['admitted_episodes']==0 and decision['retry_eligible']
 assert not list(old.glob(a.role+'_development_*'))
old=prior[-1];out=ROOT/f'dual_geometry_eval_{a.role}_e60_attempt{len(prior)+1:02d}'
plan=read(old/'plan.json')
for path,digest in plan['source_sha256'].items():assert sha256(path)==digest,path
out.mkdir(exist_ok=False);session=read(old/'session.json');session.update(resource_root=str(out),owned_worker_roots=[str(out)])
plan.update(resource_root=str(out),utc=time.time(),technical_retry=dict(attempt=len(prior)+1,prior_attempts=[str(x) for x in prior],max_attempts=3,prior_plan_sha256=sha256(old/'plan.json'),student_actions_before=0))
atomic_json(out/'session.json',session);atomic_json(out/'plan.json',plan)
job=PROJECT/'configs/experiments/ab_next_stage_20261203'/f'{out.name}.json'
atomic_json(job,dict(version='tight_project_job_v1',operation='evaluate',resource_root=str(out),stages=[dict(entry='evaluate',args=['--output',str(out)])]))
print(json.dumps(dict(job=str(job),root=str(out))))
