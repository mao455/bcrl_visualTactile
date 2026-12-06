"""Wait for completed fixed checkpoints, then run bounded read-only CPU diagnostics."""
import os,subprocess,sys,time
from pathlib import Path
from tools.ab_next_stage import ROOT,read
from visuotactile.training_resources import atomic_json
tracking=ROOT/'sensor_teacher01_cpu_transition.json';assert not tracking.exists();record=dict(pid=os.getpid(),started_utc=time.time(),formal_updates=0,physics=0,stages=[]);atomic_json(tracking,record)
while not all((ROOT/f'sensor_teacher01_local_{r}_final_audit.json').exists() for r in 'AB'):
 if time.time()>read(ROOT/'session.json')['deadline']-3600:raise RuntimeError('Finite analysis wait expired')
 for role in 'AB':
  root=ROOT/f'sensor_teacher01_local_{role}_e60_attempt01'
  if (root/'project_exit.json').exists():assert (root/'project_complete.json').exists()
 time.sleep(3)
subprocess.run([sys.executable,str(ROOT/'staging/sensor_teacher01_learning/audit_complete.py')],check=True)
children=[]
for name in ['sensor_teacher01_fit_cpu.py','sensor_teacher01_endpoint_diagnostic.py']:
 script=ROOT/'staging'/name;log=script.with_name(script.stem+'_trained.log').open('x');cmd=[sys.executable,str(script),'--candidate'];child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
 row=dict(script=str(script),pid=child.pid,started_utc=time.time());record['stages'].append(row);children.append((child,log,row));atomic_json(tracking,record)
for child,log,row in children:
 code=child.wait();log.close();row.update(exit_code=code,finished_utc=time.time());atomic_json(tracking,record)
record.update(finished_utc=time.time(),complete=all(r['exit_code']==0 for r in record['stages']));atomic_json(tracking,record)
assert record['complete']
