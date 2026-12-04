"""Two finite serial-lane collectors, staggered; retry constructors only."""
import json,os,signal,subprocess,sys,time
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
parent=ROOT/'sensor_takeover01_attempt01';tracking=parent/'transition.json';assert not tracking.exists()
record=dict(pid=os.getpid(),utc=time.time(),attempts=[],max_gpu_owners=2,lanes_per_owner=1,final_test_opened=False);atomic_json(tracking,record)
pending=[dict(r,attempt=1) for r in read(parent/'jobs.json')];running={};finished=set()
while len(finished)<2:
 assert time.time()<read(ROOT/'session.json')['deadline']-3*3600
 if pending and len(running)<2 and all((x['root']/'initialization.json').exists() and list(x['root'].glob('sensor_takeover01_*/progress.json')) for x in running.values()):
  item=pending.pop(0);root=Path(item['root']);stream=(parent/f"{item['role']}_attempt{item['attempt']:02d}.owner.log").open('x');cmd=[sys.executable,'-m','tools.tight_project','dagger','--job',item['job']]
  child=subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
  row=dict(item,owner_pid=child.pid,started_utc=time.time(),command=cmd);record['attempts'].append(row);atomic_json(tracking,record)
  running[item['role']]=dict(root=root,child=child,stream=stream,row=row,timeout_sent=False)
 for role,item in list(running.items()):
  root=item['root'];child=item['child'];row=item['row'];started=root/'project_job_started.json'
  if started.exists() and not item['timeout_sent'] and not (root/'initialization.json').exists() and child.poll() is None:
   start=read(started)
   if time.time()-start['utc']>=300:
    assert start['pid']==child.pid and not list(root.glob('sensor_takeover01_*'))
    assert read(root/'environment_initialization.json')['current_stage']=='environment_constructor_started'
    cmd=Path(f'/proc/{child.pid}/cmdline').read_bytes().replace(b'\0',b' ').decode();assert 'tools.tight_project dagger' in cmd and Path(row['job']).name in cmd
    atomic_json(root/'startup_timeout_decision.json',dict(utc=time.time(),owner_pid=child.pid,student_actions=0,expert_actions=0,admitted_episodes=0,constructor_timeout_s=300,retry_eligible=True))
    os.kill(child.pid,signal.SIGTERM);item['timeout_sent']=True
  if child.poll() is not None:
   code=child.wait();item['stream'].close();assert read(root/'project_exit.json')['children_reaped'];row.update(exit_code=code,finished_utc=time.time());del running[role];atomic_json(tracking,record)
   if code and item['timeout_sent'] and row['attempt']<3:
    out=parent/f"collect_{role}_attempt{row['attempt']+1:02d}";out.mkdir(exist_ok=False);plan=read(root/'plan.json')
    for p,digest in plan['source_sha256'].items():assert sha256(p)==digest
    plan['technical_retry']=dict(prior_attempt=str(root),attempt=row['attempt']+1,preaction_only=True);atomic_json(out/'plan.json',plan)
    session=read(root/'session.json');session.update(resource_root=str(out),owned_worker_roots=[str(out)]);atomic_json(out/'session.json',session)
    job=PROJECT/'configs/experiments/ab_next_stage_20261203'/f"sensor_takeover01_{role}_attempt{row['attempt']+1:02d}.json";atomic_json(job,dict(version='tight_project_job_v1',operation='dagger',resource_root=str(out),stages=[dict(entry='ab_sensor_teacher_takeover',args=['--output',str(out)])]))
    pending.insert(0,dict(role=role,attempt=row['attempt']+1,root=str(out),job=str(job)))
   else:finished.add(role)
 time.sleep(1)
record['finished_utc']=time.time();atomic_json(tracking,record)
subprocess.run([sys.executable,str(ROOT/'staging/sensor_takeover01/audit.py')],check=True)
print(json.dumps(record))
