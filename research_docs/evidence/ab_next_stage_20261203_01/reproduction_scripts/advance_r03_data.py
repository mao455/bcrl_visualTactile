"""After actual collection closure, prepare training data and immutable caches."""
import os,subprocess,sys,time
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.training_resources import atomic_json
parent=ROOT/'correction_round03_attempt01';record=ROOT/'r03_data_transition.json';assert not record.exists()
state=dict(pid=os.getpid(),started_utc=time.time(),stages=[],final_test_opened=False);atomic_json(record,state)
while not all((parent/f'collect_{r}_attempt{3 if r=="A" else 1:02d}/project_exit.json').exists() for r in 'AB'):
 if time.time()>read(ROOT/'session.json')['deadline']-6*3600:raise RuntimeError('Finite reserve reached')
 time.sleep(1)
def run(command):
 began=time.time();result=subprocess.run(command)
 state['stages'].append(dict(command=command,started_utc=began,finished_utc=time.time(),exit_code=result.returncode));atomic_json(record,state)
 if result.returncode:raise SystemExit(result.returncode)
for name in ['audit_r03_collection.py','install_frozen_sensor_cache.py']:
 run([sys.executable,str(ROOT/'staging'/name)])
run([sys.executable,'-m','pytest','tests/test_sensor_feedback.py','tests/test_horizon12.py','tests/test_matched_offline.py','-q'])
run([sys.executable,'-m','tools.ab_correction_r03_learning','register-data'])
command=[sys.executable,'-m','tools.tight_project','prepare','--job',str(PROJECT/'configs/experiments/ab_next_stage_20261203/correction_r03_data_attempt01.json')]
visual_started=time.time();visual=subprocess.Popen(command)
state['visual_owner_pid']=visual.pid;atomic_json(record,state)
while not (parent/'learning_data_attempt01/aggregate_complete.json').exists():
 if visual.poll() is not None:raise RuntimeError('Aggregation exited before completion')
 time.sleep(1)
geometry_command=[sys.executable,str(ROOT/'staging/extend_sensor_cache_r03.py')]
geometry_started=time.time();geometry=subprocess.Popen(geometry_command)
state['geometry_cpu_pid']=geometry.pid;atomic_json(record,state)
for child,cmd,began in [(visual,command,visual_started),(geometry,geometry_command,geometry_started)]:
 code=child.wait();state['stages'].append(dict(command=cmd,started_utc=began,finished_utc=time.time(),exit_code=code));atomic_json(record,state)
assert all(x['exit_code']==0 for x in state['stages'])
run([sys.executable,str(ROOT/'staging/prepare_frozen_rear.py')])
state['finished_utc']=time.time();atomic_json(record,state)
