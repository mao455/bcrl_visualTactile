"""At most two learning owners; audit each new-data fit, then its old-pool control."""
import os,sys,time,subprocess,json
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.training_resources import atomic_json
tracking=ROOT/'frozen_rear_training_transition.json';assert not tracking.exists()
record=dict(pid=os.getpid(),started_utc=time.time(),roles={},max_gpu_owners=2,final_test_opened=False)
atomic_json(tracking,record);workers={};logs={}
while len([x for x in record['roles'].values() if 'old_exit' in x])<2:
 if time.time()>read(ROOT/'session.json')['deadline']-6*3600:raise RuntimeError('Finite reserve reached')
 for role in 'AB':
  if role not in record['roles']:
   root=ROOT/f'r03_frozen_new_{role}_attempt01'
   if not (root/'project_exit.json').exists():continue
   assert read(root/'project_exit.json')['children_reaped'] and read(root/'project_complete.json')['stages']==5
   subprocess.run([sys.executable,str(ROOT/'staging/audit_frozen_rear.py'),role,'new','--final'],check=True)
   job=PROJECT/'configs/experiments/ab_next_stage_20261203'/f'r03_frozen_old_{role}_attempt01.json'
   logs[role]=(ROOT/'staging'/f'r03_frozen_old_{role}_attempt01.owner.log').open('x')
   cmd=[sys.executable,'-m','tools.tight_project','train','--job',str(job)]
   workers[role]=subprocess.Popen(cmd,stdout=logs[role],stderr=subprocess.STDOUT,start_new_session=True)
   record['roles'][role]=dict(new_complete_utc=time.time(),old_owner_pid=workers[role].pid,old_command=cmd)
   atomic_json(tracking,record)
  elif 'old_exit' not in record['roles'][role] and workers[role].poll() is not None:
   code=workers[role].wait();logs[role].close()
   record['roles'][role].update(old_exit=code,old_exit_utc=time.time());atomic_json(tracking,record)
   assert code==0
   root=ROOT/f'r03_frozen_old_{role}_attempt01'
   assert read(root/'project_exit.json')['children_reaped'] and read(root/'project_complete.json')['stages']==5
   subprocess.run([sys.executable,str(ROOT/'staging/audit_frozen_rear.py'),role,'old','--final'],check=True)
 time.sleep(1)
for variant in ['new','old']:
 for role in 'AB':subprocess.run([sys.executable,str(ROOT/'staging/prepare_frozen_rear_eval.py'),role,variant],check=True)
record['finished_utc']=time.time();atomic_json(tracking,record)
print(json.dumps(record),flush=True)
