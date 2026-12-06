"""Authorized sequential continuation; all scientific work uses finite project jobs."""
import json,os,subprocess,sys,time
from pathlib import Path
from visuotactile.vitac_jobs import session
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_data import read_json
root=Path(__file__).resolve().parent;deadline=json.loads((root/'pipeline_binding.json').read_text())['deadline']
atomic_json(root/'pipeline_owner.json',dict(pid=os.getpid(),started_utc=time.time(),deadline=deadline,command=sys.argv))
def wait_first():
    while not (root/'first/training/complete.json').exists():
        if (root/'owners/train_first01/project_failure.json').exists():raise RuntimeError('First training needs inspected recovery; not silently retried')
        if time.time()>deadline:raise TimeoutError('Finite pipeline deadline')
        time.sleep(5)
wait_first()
for role in ('last',):
    if not (root/role/'training/complete.json').exists():
        owner=root/'owners'/('train_'+role+'01')
        session(root/role,owner,'train',hours=min(48,(deadline-time.time())/3600),environment='configs/vitacformer_environment.json',configuration='configs/vitacformer_author_'+role+'.json')
        subprocess.run([sys.executable,'-m','tools.tight_project','train','--job',str(owner/'job.json')],check=True)
for role in ('first','last'):
    complete=read_json(root/role/'training/complete.json')
    assert complete['epoch']==60 and complete['successful_updates']==28560
# The two already registered developer families verify both final readouts online.
# These six regression opportunities never select weights or change training.
if not (root/'development/complete.json').exists():
    owner=root/'owners/formal_development01'
    session(root,owner,'development',hours=min(4,(deadline-time.time())/3600),environment='configs/vitacformer_environment.json',configuration='configs/vitacformer_author_first.json',evaluation_config='configs/vitacformer_readout_evaluation.json')
    subprocess.run([sys.executable,'-m','tools.tight_project','evaluate','--job',str(owner/'job.json')],check=True)
owner=root/'owners/final32_01'
session(root,owner,'test',hours=min(24,(deadline-time.time())/3600),environment='configs/vitacformer_environment.json',configuration='configs/vitacformer_author_first.json',evaluation_config='configs/vitacformer_readout_evaluation.json')
subprocess.run([sys.executable,'-m','tools.tight_project','evaluate','--job',str(owner/'job.json')],check=True)
atomic_json(root/'pipeline_complete.json',dict(utc=time.time(),training_complete=True,final32_attempts_exhausted=True))
