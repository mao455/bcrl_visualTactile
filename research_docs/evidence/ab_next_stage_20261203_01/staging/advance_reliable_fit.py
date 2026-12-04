"""Wait for immutable completed checkpoints, then run one bounded CPU fit audit."""
import time,subprocess,sys
from tools.ab_next_stage import ROOT,read
from visuotactile.training_resources import atomic_json
start=time.time()
while True:
 if time.time()-start>1800:raise RuntimeError('CPU fit dependency wait exhausted')
 ready=all((ROOT/f'reliable_local_r04_{r}_e60_attempt01/project_exit.json').exists() for r in 'AB')
 if ready:break
 time.sleep(10)
for r in 'AB':
 p=ROOT/f'reliable_local_r04_{r}_e60_attempt01'
 assert read(p/'project_exit.json')['children_reaped'] and read(p/'project_complete.json')['stages']==5
log=ROOT/'staging/audit_reliable_fit.log'
with log.open('x') as f:
 child=subprocess.run([sys.executable,str(ROOT/'staging/audit_reliable_fit.py')],stdout=f,stderr=subprocess.STDOUT)
atomic_json(ROOT/'reliable_fit_transition.json',dict(started_utc=start,finished_utc=time.time(),returncode=child.returncode,cpu_only=True,formal_updates=0,physics=0))
sys.exit(child.returncode)
