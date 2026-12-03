"""Close both registered attempts before installing and checking optional reuse."""
import json,os,subprocess,sys,time
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.training_resources import atomic_json
record=ROOT/'dual_closure_transition.json';assert not record.exists()
state=dict(pid=os.getpid(),started_utc=time.time(),stages=[],final_test_opened=False)
atomic_json(record,state)
while not (ROOT/'dual_geometry_eval_A_e60_attempt02/project_exit.json').exists():
 if time.time()>read(ROOT/'session.json')['deadline']-4*3600:raise RuntimeError('Finite reserve reached')
 time.sleep(1)
for role in 'AB':
 for p in ROOT.glob(f'dual_geometry_eval_{role}_e60_attempt*'):assert read(p/'project_exit.json')['children_reaped']
commands=[
 [sys.executable,str(ROOT/'staging/audit_dual_geometry_eval.py'),'dual_geometry'],
 [sys.executable,str(ROOT/'staging/audit_dual_online_geometry.py'),'dual_geometry'],
 [sys.executable,str(ROOT/'staging/publish_dual_geometry_cycle.py')],
 [sys.executable,str(ROOT/'staging/install_sensor_reuse_gate.py')],
 [sys.executable,'-m','tools.tight_project','prepare','--job',str(PROJECT/'configs/experiments/ab_next_stage_20261203/sensor_reuse_cuda_gate_attempt01.json')]]
for command in commands:
 began=time.time();result=subprocess.run(command)
 state['stages'].append(dict(command=command,started_utc=began,finished_utc=time.time(),exit_code=result.returncode));atomic_json(record,state)
 if result.returncode:raise SystemExit(result.returncode)
state['finished_utc']=time.time();atomic_json(record,state)
