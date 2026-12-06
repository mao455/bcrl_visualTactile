"""Close both finite learners, then run registered development with bounded startup retries."""
import json,os,signal,subprocess,sys,time
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
tracking=ROOT/'frontend_adapt12501_local_eval_transition01.json';assert not tracking.exists()
record=dict(pid=os.getpid(),started_utc=time.time(),learning_ready={},attempts=[],max_gpu_owners=2,
 maximum_attempts=3,startup_timeout_seconds=300,stagger_environment_constructors=True,final_test_opened=False)
atomic_json(tracking,record);pending=[];running={};finished=set()
def retry(role,attempt,old):
 assert read(old/'project_exit.json')['children_reaped']
 d=read(old/'startup_timeout_decision.json');assert d['student_actions']==d['admitted_episodes']==0
 assert not list(old.glob('*_development_*'))
 out=ROOT/f'frontend_adapt12501_local_eval_{role}_e60_attempt{attempt:02d}';out.mkdir(exist_ok=False)
 plan=read(old/'plan.json')
 for path,digest in plan['source_sha256'].items():assert sha256(path)==digest,path
 session=read(old/'session.json');session.update(resource_root=str(out),owned_worker_roots=[str(out)])
 atomic_json(out/'session.json',session)
 plan.update(resource_root=str(out),utc=time.time(),technical_retry=dict(attempt=attempt,max_attempts=3,prior_attempt=str(old),prior_plan_sha256=sha256(old/'plan.json'),student_actions_before=0))
 atomic_json(out/'plan.json',plan)
 job=PROJECT/'configs/experiments/ab_next_stage_20261203'/f'{out.name}.json'
 atomic_json(job,dict(version='tight_project_job_v1',operation='evaluate',resource_root=str(out),stages=[dict(entry='evaluate',args=['--output',str(out)])]))
while len(finished)<2:
 if time.time()>read(ROOT/'session.json')['deadline']-7200:raise RuntimeError('Finite final-evaluation reserve reached')
 active_training=0
 for role in 'AB':
  learning=ROOT/f'frontend_adapt12501_local_{role}_e60_attempt01'
  if not (learning/'project_exit.json').exists():active_training+=1;continue
  if role in record['learning_ready']:continue
  assert read(learning/'project_exit.json')['children_reaped'] and read(learning/'project_complete.json')['stages']==7
  for script,args in [('frontend_adapt12501/audit_frontend.py',[role]),('frontend_adapt12501/audit_training.py',[role,'--final']),('frontend_adapt12501/prepare_trained_eval.py',[role])]:
   subprocess.run([sys.executable,str(ROOT/'staging'/script),*args],check=True)
  record['learning_ready'][role]=dict(utc=time.time(),root=str(learning));pending.append((role,1));atomic_json(tracking,record)
 if pending and active_training+len(running)<2 and all((v['root']/'batch_progress.json').exists() for v in running.values()):
  role,attempt=pending.pop(0);root=ROOT/f'frontend_adapt12501_local_eval_{role}_e60_attempt{attempt:02d}'
  job=PROJECT/'configs/experiments/ab_next_stage_20261203'/f'{root.name}.json'
  log=(ROOT/'staging'/f'{root.name}.owner.log').open('x')
  cmd=[sys.executable,'-m','tools.tight_project','evaluate','--job',str(job)]
  worker=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  row=dict(role=role,attempt=attempt,root=str(root),owner_pid=worker.pid,command=cmd,started_utc=time.time())
  record['attempts'].append(row);atomic_json(tracking,record)
  running[role]=dict(root=root,worker=worker,log=log,row=row,timeout_sent=False)
 for role,item in list(running.items()):
  root=item['root'];worker=item['worker'];row=item['row'];start=root/'project_job_started.json'
  if start.exists() and not item['timeout_sent'] and not (root/'batch_progress.json').exists() and worker.poll() is None:
   began=read(start)
   if time.time()-began['utc']>=300:
    assert read(root/'environment_initialization.json')['current_stage']=='environment_constructor_started'
    assert not list(root.glob('*_development_*')) and began['pid']==worker.pid
    assert read(PROJECT/'configs/experiments/ab_next_stage_20261203'/f'{root.name}.json')==began['job']
    cmd=Path(f'/proc/{worker.pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
    assert 'tools.tight_project evaluate' in cmd and root.name in cmd
    atomic_json(root/'startup_timeout_decision.json',dict(utc=time.time(),age_seconds=time.time()-began['utc'],owner_pid=worker.pid,
     command=cmd,reason='Registered300s constructor timeout before actual control',admitted_episodes=0,student_actions=0,retry_eligible=True,attempt=row['attempt'],max_attempts=3))
    os.kill(worker.pid,signal.SIGTERM);item['timeout_sent']=True
  if worker.poll() is not None:
   code=worker.wait();item['log'].close();assert read(root/'project_exit.json')['children_reaped']
   row.update(exit_code=code,finished_utc=time.time());atomic_json(tracking,record);del running[role]
   if code and item['timeout_sent'] and row['attempt']<3:
    retry(role,row['attempt']+1,root);pending.insert(0,(role,row['attempt']+1))
   else:finished.add(role)
 time.sleep(1)
record['finished_utc']=time.time();atomic_json(tracking,record)
subprocess.run([sys.executable,str(ROOT/'staging/frontend_adapt12501/audit_complete.py')],check=True)
for script in ['audit_trained_eval.py','audit_trained_geometry.py']:
 subprocess.run([sys.executable,str(ROOT/'staging/frontend_adapt12501'/script)],check=True)
print(json.dumps(record),flush=True)
