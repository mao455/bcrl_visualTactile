"""Close collection, audit labels, then prepare real visual and geometry caches."""
import json,os,subprocess,sys,time
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.training_resources import atomic_json
parent=ROOT/'correction_round02_attempt01';record=ROOT/'r02_data_transition.json';assert not record.exists()
state=dict(pid=os.getpid(),started_utc=time.time(),stages=[],final_test_opened=False);atomic_json(record,state)
while not all((parent/f'collect_{r}_attempt02/project_exit.json').exists() for r in 'AB'):
 if time.time()>read(ROOT/'session.json')['deadline']-4*3600:raise RuntimeError('Finite reserve reached')
 time.sleep(1)
commands=[
 [sys.executable,str(ROOT/'staging/audit_r02_collection.py')],
 [sys.executable,str(ROOT/'staging/install_r02_learning.py')],
 [sys.executable,'-m','pytest','tests/test_sensor_feedback.py','tests/test_horizon12.py','tests/test_matched_offline.py','-q'],
 [sys.executable,'-m','tools.ab_correction_r02_learning','register-data'],
 [sys.executable,'-m','tools.tight_project','prepare','--job',str(PROJECT/'configs/experiments/ab_next_stage_20261203/correction_r02_data_attempt01.json')],
 [sys.executable,str(ROOT/'staging/extend_sensor_cache_r02.py')]]
for command in commands:
 began=time.time();result=subprocess.run(command)
 state['stages'].append(dict(command=command,started_utc=began,finished_utc=time.time(),exit_code=result.returncode));atomic_json(record,state)
 if result.returncode:raise SystemExit(result.returncode)
state['finished_utc']=time.time();atomic_json(record,state)
