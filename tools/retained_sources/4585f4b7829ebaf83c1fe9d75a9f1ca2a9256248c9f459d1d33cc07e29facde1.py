"""Wait for the registered training owner, then reload and exhaust C32 only."""
import json,os,subprocess,sys,time,traceback
from pathlib import Path
from visuotactile.training_resources import atomic_json
root=Path('outputs/visuotactile/run/transdex_C_20261201_01').resolve();folder=Path(__file__).resolve().parent
atomic_json(root/'continuation_owner.json',dict(pid=os.getpid(),started_utc=time.time(),scope='Wait, strict final reload, fixed C32 evaluation only'))
try:
 while not (root/'project_complete.json').exists():
  if (root/'project_failure.json').exists():raise RuntimeError((root/'project_failure.json').read_text())
  if time.time()>=json.loads((root/'session.json').read_text())['deadline']:raise RuntimeError('Original finite deadline')
  atomic_json(root/'continuation_status.json',dict(phase='waiting for formal training',utc=time.time()));time.sleep(30)
 for name in ('terminal_reload.py','evaluate_C.py'):
  atomic_json(root/'continuation_status.json',dict(phase=name,utc=time.time()))
  with (root/(name+'.log')).open('x') as log:subprocess.run([sys.executable,str(folder/name)],stdout=log,stderr=subprocess.STDOUT,check=True)
 atomic_json(root/'continuation_complete.json',dict(utc=time.time(),scope='C formal training, terminal reload, and public32 opportunities closed'))
except BaseException:
 atomic_json(root/'continuation_failure.json',dict(utc=time.time(),traceback=traceback.format_exc()));raise
finally:atomic_json(root/'continuation_exit.json',dict(pid=os.getpid(),utc=time.time()))
