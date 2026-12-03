"""Execute only the pre-frozen final schedule; no plan, model or family mutation."""
import json,os,signal,subprocess,sys,time
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
root=ROOT/'final32_frozen_01';tracking=root/'transition.json';assert not tracking.exists()
freeze=read(root/'freeze.json');assert sha256(root/'freeze.json')==read(root/'freeze.binding.json')['sha256']
pending=read(root/'dispatch.json')['jobs'];running={};record=dict(pid=os.getpid(),started_utc=time.time(),attempts=[],max_gpu_owners=2,startup_timeout_seconds=300,active_stall_timeout_seconds=300,maximum_startup_attempts=3,scope='128 frozen unique opportunities; no family replacement or physical-failure retry')
atomic_json(tracking,record)
while pending or running:
 if pending and len(running)<2 and all((Path(v['row']['root'])/'batch_progress.json').exists() for v in running.values()):
  if time.time()>freeze['deadline']-15*60:
   record['undispatched_due_to_deadline']=pending;pending=[];atomic_json(tracking,record)
  else:
   row=pending.pop(0);out=Path(row['root']);frozen=freeze['plans'][str(out)]
   assert sha256(row['job'])==frozen['job_sha256'] and sha256(out/'plan.json')==frozen['sha256']
   log=(root/f'{out.name}.owner.log').open('x');cmd=[sys.executable,'-m','tools.tight_project','evaluate','--job',row['job']]
   worker=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   row.update(owner_pid=worker.pid,started_utc=time.time(),command=cmd);record['attempts'].append(row);atomic_json(tracking,record)
   running[out.name]=dict(row=row,worker=worker,log=log,stop_sent=False,startup_failure=False)
 for identity,item in list(running.items()):
  row=item['row'];out=Path(row['root']);worker=item['worker'];start=out/'project_job_started.json'
  if start.exists() and not item['stop_sent'] and worker.poll() is None:
   began=read(start);progress=out/'batch_progress.json';startup=not progress.exists()
   aged=(time.time()-began['utc']>=300 if startup else time.time()-read(progress)['utc']>=300)
   if aged:
    assert began['pid']==worker.pid and read(row['job'])==began['job']
    argv=[x.decode() for x in Path(f'/proc/{worker.pid}/cmdline').read_bytes().split(b'\0') if x]
    assert '-m' in argv and argv[argv.index('-m')+1]=='tools.tight_project' and row['job'] in argv
    if startup:
     assert read(out/'environment_initialization.json')['current_stage']=='environment_constructor_started'
     assert not any((out/c['name']).exists() for c in read(out/'plan.json')['cases'])
     decision=dict(utc=time.time(),age_seconds=time.time()-began['utc'],owner_pid=worker.pid,command=argv,student_actions=0,admitted_episodes=0,retry_eligible=True,attempt=row['attempt'],max_attempts=3,reason='Frozen300s constructor deadline before admission or action')
     atomic_json(out/'startup_timeout_decision.json',decision);item['startup_failure']=True
    else:atomic_json(out/'active_stall_decision.json',dict(utc=time.time(),owner_pid=worker.pid,last_progress=read(progress),retry_eligible=False,reason='No observed active batch progress for300s; preserve completed results and unknown remaining opportunities'))
    os.kill(worker.pid,signal.SIGTERM);item['stop_sent']=True
  if worker.poll() is not None:
   code=worker.wait();item['log'].close();assert read(out/'project_exit.json')['children_reaped']
   row.update(exit_code=code,finished_utc=time.time());del running[identity];atomic_json(tracking,record)
   if code and item['startup_failure'] and row['attempt']<3:
    attempt=row['attempt']+1;new=out.with_name(out.name.rsplit('attempt',1)[0]+f'attempt{attempt:02d}');registered=freeze['plans'][str(new)]
    assert registered['previous_attempt']==str(out) and registered['attempt']==attempt
    pending.insert(0,dict(key=row['key'],wave=row['wave'],root=str(new),job=registered['job'],attempt=attempt))
 time.sleep(1)
record['finished_utc']=time.time();atomic_json(tracking,record);print(json.dumps(record))
