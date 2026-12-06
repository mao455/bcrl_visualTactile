"""Preserve the original CLI failure; run only C's not-yet-started rear stage."""
import os,subprocess,sys,time,traceback
from pathlib import Path
from visuotactile.training_resources import atomic_json
root=Path('outputs/visuotactile/run/transdex_C_20261201_01').resolve()
owner=root/'owners/backend_start_recovery01';folder=Path(__file__).resolve().parent
atomic_json(root/'recovery_continuation_owner.json',dict(pid=os.getpid(),utc=time.time(),owner=str(owner)))
try:
 with (owner/'unified_owner.log').open('x') as log:
  subprocess.run([sys.executable,'-m','tools.tight_project','train','--job',str(owner/'job.json')],stdout=log,stderr=subprocess.STDOUT,check=True)
 atomic_json(root/'pipeline_complete.json',dict(utc=time.time(),frontend_owner=str(root/'project_job_started.json'),rear_owner=str(owner/'project_complete.json'),prior_failure_preserved=True))
 for name in ('terminal_reload.py','evaluate_C.py'):
  atomic_json(root/'continuation_status.json',dict(phase=name,utc=time.time()))
  with (root/(name+'.log')).open('x') as log:
   subprocess.run([sys.executable,str(folder/name)],stdout=log,stderr=subprocess.STDOUT,check=True)
 atomic_json(root/'continuation_complete.json',dict(utc=time.time(),scope='C formal training, terminal reload, and public32 opportunities closed',recovery_owner=str(owner)))
except BaseException:
 atomic_json(root/'recovery_continuation_failure.json',dict(utc=time.time(),traceback=traceback.format_exc()));raise
finally:
 atomic_json(root/'recovery_continuation_exit.json',dict(pid=os.getpid(),utc=time.time()))
