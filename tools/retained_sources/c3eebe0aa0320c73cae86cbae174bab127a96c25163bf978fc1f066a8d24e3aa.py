"""Wait for both registered fixed checkpoints, then run only recorded-history CPU diagnosis."""
import os,sys,time,subprocess
from tools.ab_next_stage import ROOT,read
from visuotactile.training_resources import atomic_json
out=ROOT/'local_feedback_r04_fit_transition.json';assert not out.exists();began=time.time();deadline=read(ROOT/'session.json')['deadline']
record=dict(pid=os.getpid(),started_utc=began,formal_updates=0,new_physics=0,gpu_jobs=0);atomic_json(out,record)
while not all((ROOT/f'local_feedback_r04_{r}_e60_attempt01/project_exit.json').exists() for r in 'AB'):
 assert time.time()<deadline;time.sleep(5)
for role in 'AB':
 root=ROOT/f'local_feedback_r04_{role}_e60_attempt01';assert read(root/'project_exit.json')['children_reaped'] and (root/'project_complete.json').exists()
cmd=[sys.executable,str(ROOT/'staging/audit_local_feedback_r04_fit.py')];record.update(command=cmd,diagnostic_started_utc=time.time());atomic_json(out,record)
result=subprocess.run(cmd);record.update(exit_code=result.returncode,finished_utc=time.time());atomic_json(out,record);sys.exit(result.returncode)
