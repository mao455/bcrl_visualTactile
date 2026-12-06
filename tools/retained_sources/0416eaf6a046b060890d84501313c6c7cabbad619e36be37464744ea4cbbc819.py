"""Run the four frozen fresh-development policies with two owned GPU jobs at most."""
import copy,json,os,signal,subprocess,sys,time
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
root=ROOT/'fresh_development16_20261204_01';tracking=root/'transition.json';assert not tracking.exists()
pending=[dict(j,attempt=1) for j in read(root/'dispatch.json')['jobs']];running={};finished=[]
record=dict(pid=os.getpid(),started_utc=time.time(),attempts=[],max_gpu_owners=2,maximum_attempts=3,
 startup_timeout_seconds=300,stagger_environment_constructors=True,final_test_opened=False)
atomic_json(tracking,record)
def retry(row):
 old=Path(row['root']);assert read(old/'project_exit.json')['children_reaped']
 decision=read(old/'startup_timeout_decision.json');assert decision['student_actions']==decision['admitted_episodes']==0
 plan=read(old/'plan.json');assert not any((old/c['name']).exists() for c in plan['cases'])
 attempt=row['attempt']+1;out=root/f"{row['key']}_attempt{attempt:02d}";out.mkdir(exist_ok=False)
 for p,digest in plan['source_sha256'].items():assert sha256(p)==digest
 session=read(old/'session.json');session.update(resource_root=str(out),owned_worker_roots=[str(out)])
 atomic_json(out/'session.json',session)
 plan.update(resource_root=str(out),utc=time.time(),technical_retry=dict(attempt=attempt,max_attempts=3,prior_attempt=str(old),prior_plan_sha256=sha256(old/'plan.json'),student_actions_before=0))
 atomic_json(out/'plan.json',plan)
 job=PROJECT/'configs/experiments/ab_next_stage_20261203'/f"fresh_development16_{row['key']}_attempt{attempt:02d}.json"
 atomic_json(job,dict(version='tight_project_job_v1',operation='evaluate',resource_root=str(out),stages=[dict(entry='evaluate',args=['--output',str(out)])]))
 return dict(key=row['key'],root=str(out),job=str(job),attempt=attempt)
while pending or running:
 if pending and len(running)<2 and all((Path(v['row']['root'])/'batch_progress.json').exists() for v in running.values()):
  assert time.time()<read(ROOT/'session.json')['deadline']-3600
  row=pending.pop(0);out=Path(row['root']);log=(root/f"{out.name}.owner.log").open('x')
  command=[sys.executable,'-m','tools.tight_project','evaluate','--job',row['job']]
  worker=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  row.update(owner_pid=worker.pid,command=command,started_utc=time.time());record['attempts'].append(row)
  atomic_json(tracking,record);running[row['key']]=dict(row=row,worker=worker,log=log,timeout_sent=False)
 for key,item in list(running.items()):
  row=item['row'];out=Path(row['root']);worker=item['worker'];started=out/'project_job_started.json'
  if started.exists() and not item['timeout_sent'] and not (out/'batch_progress.json').exists() and worker.poll() is None:
   began=read(started)
   if time.time()-began['utc']>=300:
    assert read(out/'environment_initialization.json')['current_stage']=='environment_constructor_started'
    assert not any((out/c['name']).exists() for c in read(out/'plan.json')['cases'])
    assert began['pid']==worker.pid and read(row['job'])==began['job']
    command=Path(f'/proc/{worker.pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
    assert 'tools.tight_project evaluate' in command and Path(row['job']).name in command
    atomic_json(out/'startup_timeout_decision.json',dict(utc=time.time(),age_seconds=time.time()-began['utc'],owner_pid=worker.pid,
     command=command,reason='Registered300s constructor timeout before actual control',admitted_episodes=0,student_actions=0,
     retry_eligible=True,attempt=row['attempt'],max_attempts=3))
    os.kill(worker.pid,signal.SIGTERM);item['timeout_sent']=True
  if worker.poll() is not None:
   code=worker.wait();item['log'].close();assert read(out/'project_exit.json')['children_reaped']
   row.update(exit_code=code,finished_utc=time.time());atomic_json(tracking,record);del running[key]
   if code and item['timeout_sent'] and row['attempt']<3:pending.insert(0,retry(row))
   else:finished.append(key)
 time.sleep(1)
record.update(finished_utc=time.time(),finished_keys=finished);atomic_json(tracking,record)
print(json.dumps(record))

subprocess.run([sys.executable,str(ROOT/'staging/fresh_development16/audit.py')],check=True)
