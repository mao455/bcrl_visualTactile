"""Finite R04: close collection, verify labels, prepare caches, train two local heads."""
import os,subprocess,sys,time,shutil
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
parent=ROOT/'correction_round04_attempt01';stage=ROOT/'staging';tracking=ROOT/'r04_learning_transition02.json'
assert not tracking.exists()
state=dict(pid=os.getpid(),started_utc=time.time(),stages=[],max_gpu_owners=2,final_test_opened=False);atomic_json(tracking,state)
def run(command):
 began=time.time();result=subprocess.run(command)
 state['stages'].append(dict(command=command,started_utc=began,finished_utc=time.time(),exit_code=result.returncode));atomic_json(tracking,state)
 if result.returncode:raise RuntimeError(f'Pipeline stage failed: {command}')
def finite():
 if time.time()>read(ROOT/'session.json')['deadline']-8*3600:raise RuntimeError('Final evaluation reserve reached')
while not read(parent/'transition.json').get('finished_utc'):
 finite();time.sleep(2)
for row in read(parent/'transition.json')['attempts']:assert read(Path(row['root'])/'project_exit.json')['children_reaped']
run([sys.executable,str(stage/'audit_r04_collection.py')])
audit=read(parent/'audit_v1/summary.json')
assert audit['admitted_corrections']>0 and not any(x['technical_unknown'] for x in audit['summaries'])
# No production mutations until every actual collection owner has exited.
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:argv=[x.decode() for x in (p/'cmdline').read_bytes().split(b'\0') if x];cmd=' '.join(argv)
 except (FileNotFoundError,ProcessLookupError,PermissionError):continue
 if '-m' in argv and argv[argv.index('-m')+1:argv.index('-m')+2]==['tools.tight_project'] and 'ab_next_stage_20261203' in cmd:raise RuntimeError(f'Active scientific owner: {p.name}')
module=PROJECT/'tools/ab_correction_r04_learning.py';assert not module.exists()
source=stage/'ab_correction_r04_learning.py';compile(source.read_text(),str(module),'exec');shutil.copy2(source,module)
p=PROJECT/'tools/tight_project.py';before=sha256(p);old=p.read_text();needle='ENTRIES = {\n';assert old.count(needle)==1
new=old.replace(needle,needle+'    "ab_correction_r04_aggregate": ("prepare", "tools.ab_correction_r04_learning", []),\n');compile(new,str(p),'exec');p.write_text(new)
atomic_json(ROOT/'r04_production_installation.json',dict(utc=time.time(),source=str(source),source_sha256=sha256(source),destination=str(module),destination_sha256=sha256(module),entry_before_sha256=before,entry_after_sha256=sha256(p),all_collection_owners_reaped=True))
run([sys.executable,'-m','tools.ab_correction_r04_learning','register-data'])
command=[sys.executable,'-m','tools.tight_project','prepare','--job',str(PROJECT/'configs/experiments/ab_next_stage_20261203/correction_r04_data_attempt01.json')]
started=time.time();visual=subprocess.Popen(command);state['visual_owner_pid']=visual.pid;atomic_json(tracking,state)
while not (parent/'learning_data_attempt01/aggregate_complete.json').exists():
 finite()
 if visual.poll() is not None:raise RuntimeError('Visual owner exited before aggregation')
 time.sleep(1)
gcmd=[sys.executable,str(stage/'extend_sensor_cache_r04.py')];gstarted=time.time();geometry=subprocess.Popen(gcmd)
state['geometry_cpu_pid']=geometry.pid;atomic_json(tracking,state)
for worker,cmd,began in [(visual,command,started),(geometry,gcmd,gstarted)]:
 code=worker.wait();state['stages'].append(dict(command=cmd,started_utc=began,finished_utc=time.time(),exit_code=code));atomic_json(tracking,state)
assert all(r['exit_code']==0 for r in state['stages'])
assert read(parent/'learning_data_attempt01/project_exit.json')['children_reaped']
run([sys.executable,str(stage/'prepare_local_feedback_r04.py')])
workers=[]
for row in read(ROOT/'local_feedback_r04_jobs.json'):
 log=(stage/f"local_feedback_r04_{row['role']}.owner.log").open('x')
 cmd=[sys.executable,'-m','tools.tight_project','train','--job',row['job']]
 began=time.time();worker=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 workers.append((worker,log,row,cmd,began))
 state.setdefault('learning',[]).append(dict(row,owner_pid=worker.pid,started_utc=began));atomic_json(tracking,state)
eval_log=(stage/'local_feedback_r04_evaluation.log').open('x')
eval_command=[sys.executable,str(stage/'advance_local_feedback_r04_eval.py')]
evaluator=subprocess.Popen(eval_command,stdout=eval_log,stderr=subprocess.STDOUT,start_new_session=True)
state['evaluation_transition_pid']=evaluator.pid;atomic_json(tracking,state)
for worker,log,row,cmd,began in workers:
 code=worker.wait();log.close();state['stages'].append(dict(command=cmd,started_utc=began,finished_utc=time.time(),exit_code=code));atomic_json(tracking,state)
 if code:raise RuntimeError(f"Learning failed: {row['role']}")
code=evaluator.wait();eval_log.close();assert code==0
state['finished_utc']=time.time();atomic_json(tracking,state)
print(state)
