"""Finite continuation after native batch-size repair; never replay consumed outcomes."""
import json,os,signal,subprocess,sys,time
from pathlib import Path
from visuotactile.vitac_jobs import session
from visuotactile.training_resources import atomic_json
root=Path(__file__).resolve().parent
original=json.loads((root/'pipeline_binding.json').read_text());deadline=original['deadline']
while not (root/'owners/formal_development01/project_exit.json').exists():
    if time.time()>deadline:raise TimeoutError('Original pipeline deadline')
    time.sleep(1)
old=Path('/proc/8147/cmdline')
if old.exists() and str(root/'continue_pipeline_resume_20261129_201230.py') in old.read_bytes().decode():
    os.kill(8147,signal.SIGCONT)  # Failed check=True child makes the superseded driver exit.
prior=root/'pipeline_owner.json'
if prior.exists():(root/'pipeline_owner_before_batch_repair.json').write_bytes(prior.read_bytes())
atomic_json(prior,dict(pid=os.getpid(),started_utc=time.time(),deadline=deadline,command=sys.argv,operational_recovery='max2 physical lanes; prior per-role attempt counts retained'))
for role in ('first','last'):
    d=json.loads((root/role/'training/complete.json').read_text());assert d['epoch']==60 and d['successful_updates']==28560
for phase,name,hours in [('development','formal_development_recovery02',4),('test','final32_01',24)]:
    owner=root/'owners'/name
    session(root,owner,phase,hours=min(hours,(deadline-time.time())/3600),environment='configs/vitacformer_environment.json',configuration='configs/vitacformer_author_first.json',evaluation_config='configs/vitacformer_readout_evaluation.json')
    subprocess.run([sys.executable,'-m','tools.tight_project','evaluate','--job',str(owner/'job.json')],check=True)
atomic_json(root/'pipeline_complete.json',dict(utc=time.time(),training_complete=True,final32_attempts_exhausted=True,operational_recovery='max2 physical lanes; preserve all prior attempts'))
