"""Execute registered frozen-policy estimator comparisons with bounded startup retries."""
import json,os,signal,subprocess,sys,time
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
tracking=ROOT/'rear_reinitialize_r04_eval_transition.json';assert not tracking.exists()
reg=read(ROOT/'rear_reinitialize_r04_evaluation_registration.json');pending=[dict(j,attempt=1) for j in reg['jobs']];running={}
record=dict(pid=os.getpid(),started_utc=time.time(),attempts=[],max_gpu_owners=2,maximum_attempts=3,startup_timeout_seconds=300,final_test_opened=False);atomic_json(tracking,record)
while pending or running:
 assert time.time()<read(ROOT/'session.json')['deadline']-3600
 if pending and len(running)<2 and all((Path(x['row']['root'])/'batch_progress.json').exists() for x in running.values()):
  row=pending.pop(0);out=Path(row['root']);log=(ROOT/'staging'/f'{out.name}.owner.log').open('x');cmd=[sys.executable,'-m','tools.tight_project','evaluate','--job',row['job']]
  child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);row.update(owner_pid=child.pid,command=cmd,started_utc=time.time());record['attempts'].append(row);atomic_json(tracking,record);running[row['role']]=dict(row=row,child=child,log=log,timeout=False)
 for role,item in list(running.items()):
  row=item['row'];out=Path(row['root']);child=item['child'];started=out/'project_job_started.json'
  if started.exists() and child.poll() is None and not item['timeout'] and not (out/'batch_progress.json').exists():
   begin=read(started)
   if time.time()-begin['utc']>=300:
    assert begin['pid']==child.pid and read(row['job'])==begin['job']
    assert read(out/'environment_initialization.json')['current_stage']=='environment_constructor_started'
    assert not list(out.glob('*_development_*'))
    argv=[x.decode() for x in Path(f'/proc/{child.pid}/cmdline').read_bytes().split(b'\0') if x]
    assert '-m' in argv and argv[argv.index('-m')+1]=='tools.tight_project' and row['job'] in argv
    atomic_json(out/'startup_timeout_decision.json',dict(utc=time.time(),owner_pid=child.pid,command=argv,age_seconds=time.time()-begin['utc'],student_actions=0,admitted_episodes=0,retry_eligible=True,attempt=row['attempt'],max_attempts=3,reason='Registered300s pre-action constructor limit'))
    os.kill(child.pid,signal.SIGTERM);item['timeout']=True
  if child.poll() is not None:
   code=child.wait();item['log'].close();assert read(out/'project_exit.json')['children_reaped'];row.update(exit_code=code,finished_utc=time.time());del running[role];atomic_json(tracking,record)
   if code and item['timeout'] and row['attempt']<3:
    attempt=row['attempt']+1;new=out.with_name(out.name.rsplit('attempt',1)[0]+f'attempt{attempt:02d}');new.mkdir(exist_ok=False);plan=read(out/'plan.json');session=read(out/'session.json')
    for p,d in plan['source_sha256'].items():assert sha256(p)==d,p
    session.update(resource_root=str(new),owned_worker_roots=[str(new)]);atomic_json(new/'session.json',session)
    plan.update(resource_root=str(new),utc=time.time(),technical_retry=dict(attempt=attempt,max_attempts=3,prior_attempt=str(out),prior_plan_sha256=sha256(out/'plan.json'),student_actions_before=0));atomic_json(new/'plan.json',plan)
    job=PROJECT/'configs/experiments/ab_next_stage_20261203'/f'{new.name}.json';atomic_json(job,dict(version='tight_project_job_v1',operation='evaluate',resource_root=str(new),stages=[dict(entry='evaluate',args=['--output',str(new)])]))
    pending.insert(0,dict(role=role,attempt=attempt,root=str(new),job=str(job),reference=row['reference'],backend_sha256=row['backend_sha256']))
 time.sleep(1)
record['finished_utc']=time.time();atomic_json(tracking,record)
for script in ['audit_eval.py','audit_online_geometry.py']:
 subprocess.run([sys.executable,str(ROOT/'staging/rear_reinit'/script)],check=True)
print(json.dumps(record))
