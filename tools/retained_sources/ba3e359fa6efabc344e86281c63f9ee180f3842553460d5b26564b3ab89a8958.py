"""Finite CPU continuation only; wait for actual formal learners, no physics."""
import os,sys,time,subprocess
from tools.ab_next_stage import ROOT,read
from visuotactile.training_resources import atomic_json
out=ROOT/'sensor_target_r04_fit_transition.json';assert not out.exists();d=dict(pid=os.getpid(),started_utc=time.time(),cpu_only=True,new_physics=0,formal_updates=0);atomic_json(out,d)
while not (ROOT/'sensor_target_r04_training_complete.json').exists():
 for role in 'AB':
  root=ROOT/f'sensor_target_r04_{role}_e60_attempt01'
  if (root/'project_exit.json').exists():assert (root/'project_complete.json').exists(),'Failed learning preserved'
 assert time.time()<read(ROOT/'session.json')['deadline']-3600
 time.sleep(5)
assert read(ROOT/'sensor_target_r04_training_complete.json')['complete']
log=(ROOT/'staging/sensor_target_r04_fit_cpu.log').open('x');child=subprocess.Popen([sys.executable,str(ROOT/'staging/audit_sensor_target_fit.py')],stdout=log,stderr=subprocess.STDOUT);d['child_pid']=child.pid;atomic_json(out,d);code=child.wait();log.close();d.update(exit_code=code,finished_utc=time.time());atomic_json(out,d);sys.exit(code)
