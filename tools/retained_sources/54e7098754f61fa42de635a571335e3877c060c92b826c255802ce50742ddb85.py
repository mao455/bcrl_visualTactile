"""After completed long GPU gate, install validated training opt-in, then run frozen estimator comparison."""
import os,sys,time,subprocess
from pathlib import Path
from tools.ab_next_stage import ROOT,read
from visuotactile.training_resources import atomic_json
out=ROOT/'rear_reinitialize_r04_transition.json';assert not out.exists();record=dict(pid=os.getpid(),started_utc=time.time(),stages=[],formal_learning_started=False,final_test_opened=False);atomic_json(out,record)
gate=ROOT/'rear_reinitialize_gate_r04_attempt02'
while not (gate/'project_exit.json').exists():
 assert time.time()<read(ROOT/'session.json')['deadline']-3600;time.sleep(2)
assert read(gate/'project_exit.json')['children_reaped'] and read(gate/'result.json')['passed']
for script in ['frozen_history/install_after_gpu.py','rear_reinit/prepare_eval.py','rear_reinit/advance_eval.py']:
 command=[sys.executable,str(ROOT/'staging'/script)];row=dict(command=command,started_utc=time.time());record['stages'].append(row);atomic_json(out,record)
 code=subprocess.run(command).returncode;row.update(exit_code=code,finished_utc=time.time());atomic_json(out,record)
 if code:sys.exit(code)
record['finished_utc']=time.time();atomic_json(out,record)
