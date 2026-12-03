"""Execute four registered development arms with staggered Kit starts and bounded retries."""
import json,os,signal,subprocess,sys,time
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
tracking=ROOT/'frozen_rear_eval_transition.json';assert not tracking.exists()
record=dict(pid=os.getpid(),started_utc=time.time(),attempts=[],max_gpu_owners=2,maximum_attempts=3,
 startup_timeout_seconds=300,stagger_environment_constructors=True,final_test_opened=False)
atomic_json(tracking,record)
while not read(ROOT/'frozen_rear_training_transition.json').get('finished_utc'):
 if time.time()>read(ROOT/'session.json')['deadline']-5*3600:raise RuntimeError('Finite evaluation reserve reached')
 time.sleep(1)
pending=[(v,r,1) for v in ['new','old'] for r in 'AB'];running={}
def retry(variant,role,attempt,old):
 assert read(old/'project_exit.json')['children_reaped']
 d=read(old/'startup_timeout_decision.json');assert d['student_actions']==0 and d['admitted_episodes']==0
 assert not list(old.glob('*_development_*'))
 out=ROOT/f'r03_frozen_eval_{variant}_{role}_attempt{attempt:02d}';out.mkdir(exist_ok=False)
 plan=read(old/'plan.json')
 for path,digest in plan['source_sha256'].items():assert sha256(path)==digest,path
 session=read(old/'session.json');session.update(resource_root=str(out),owned_worker_roots=[str(out)])
 atomic_json(out/'session.json',session)
 plan.update(resource_root=str(out),utc=time.time(),technical_retry=dict(attempt=attempt,max_attempts=3,prior_attempt=str(old),prior_plan_sha256=sha256(old/'plan.json'),student_actions_before=0))
 atomic_json(out/'plan.json',plan)
 job=PROJECT/'configs/experiments/ab_next_stage_20261203'/f'{out.name}.json'
 atomic_json(job,dict(version='tight_project_job_v1',operation='evaluate',resource_root=str(out),stages=[dict(entry='evaluate',args=['--output',str(out)])]))
while pending or running:
 if time.time()>read(ROOT/'session.json')['deadline']-3600:raise RuntimeError('Finite evaluation reserve reached')
 if pending and len(running)<2 and all((v['root']/'batch_progress.json').exists() for v in running.values()):
  variant,role,attempt=pending.pop(0);root=ROOT/f'r03_frozen_eval_{variant}_{role}_attempt{attempt:02d}'
  job=PROJECT/'configs/experiments/ab_next_stage_20261203'/f'{root.name}.json'
  log=(ROOT/'staging'/f'{root.name}.owner.log').open('x')
  cmd=[sys.executable,'-m','tools.tight_project','evaluate','--job',str(job)]
  worker=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  row=dict(variant=variant,role=role,attempt=attempt,root=str(root),owner_pid=worker.pid,command=cmd,started_utc=time.time())
  record['attempts'].append(row);atomic_json(tracking,record)
  running[(variant,role)]=dict(root=root,worker=worker,log=log,row=row,timeout_sent=False)
 for key,item in list(running.items()):
  root=item['root'];worker=item['worker'];row=item['row'];start=root/'project_job_started.json'
  if start.exists() and not item['timeout_sent'] and not (root/'batch_progress.json').exists() and worker.poll() is None:
   began=read(start)
   if time.time()-began['utc']>=300:
    state=read(root/'environment_initialization.json')
    assert state['current_stage']=='environment_constructor_started' and not list(root.glob('*_development_*'))
    assert began['pid']==worker.pid and read(PROJECT/'configs/experiments/ab_next_stage_20261203'/f'{root.name}.json')==began['job']
    cmd=Path(f'/proc/{worker.pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
    assert 'tools.tight_project evaluate' in cmd and root.name in cmd
    atomic_json(root/'startup_timeout_decision.json',dict(utc=time.time(),age_seconds=time.time()-began['utc'],owner_pid=worker.pid,
     command=cmd,reason='Registered300s constructor timeout before actual control',admitted_episodes=0,student_actions=0,retry_eligible=True,attempt=row['attempt'],max_attempts=3))
    os.kill(worker.pid,signal.SIGTERM);item['timeout_sent']=True
  if worker.poll() is not None:
   code=worker.wait();item['log'].close();assert read(root/'project_exit.json')['children_reaped']
   row.update(exit_code=code,finished_utc=time.time());atomic_json(tracking,record);del running[key]
   if code and item['timeout_sent'] and row['attempt']<3:
    retry(row['variant'],row['role'],row['attempt']+1,root);pending.insert(0,(row['variant'],row['role'],row['attempt']+1))
 time.sleep(1)
record['finished_utc']=time.time();atomic_json(tracking,record)
for variant in ['new','old']:
 subprocess.run([sys.executable,str(ROOT/'staging/audit_frozen_rear_eval.py'),variant],check=True)
print(json.dumps(record),flush=True)
