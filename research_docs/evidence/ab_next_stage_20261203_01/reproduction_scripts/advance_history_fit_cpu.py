"""After both finite learners close, run one CPU conditional-fit diagnostic alongside development."""
import os,subprocess,sys,time
from pathlib import Path
from tools.ab_next_stage import ROOT,read
from visuotactile.training_resources import atomic_json
out=ROOT/'history_local_r04_fit_transition.json';assert not out.exists();receipt=dict(pid=os.getpid(),started_utc=time.time(),scientific_gpu_owners=0,final_test_opened=False);atomic_json(out,receipt)
while not (ROOT/'history_local_r04_training_complete.json').exists():
 assert time.time()<read(ROOT/'session.json')['deadline']-3600
 roots=[ROOT/f'history_local_r04_{role}_e60_attempt01' for role in 'AB']
 if all((r/'project_exit.json').exists() for r in roots):
  for r in roots:assert read(r/'project_exit.json')['children_reaped'] and read(r/'project_complete.json')['stages']==5
  if all((ROOT/f'history_local_r04_{role}_final_audit.json').exists() for role in 'AB'):
   subprocess.run([sys.executable,str(ROOT/'staging/history_local_learning/audit_complete.py')],check=True);break
 time.sleep(3)
assert read(ROOT/'history_local_r04_training_complete.json')['complete']
with (ROOT/'staging/history_local_r04_fit_cpu.log').open('x') as log:
 receipt['fit_started_utc']=time.time();atomic_json(out,receipt)
 proc=subprocess.run([sys.executable,str(ROOT/'staging/audit_history_local_r04_fit.py')],stdout=log,stderr=subprocess.STDOUT)
receipt.update(exit_code=proc.returncode,finished_utc=time.time());atomic_json(out,receipt);sys.exit(proc.returncode)
