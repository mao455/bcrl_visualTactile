"""Run two registered matched-estimator local learners, then automatically audit/evaluate."""
import os,subprocess,sys,time
from pathlib import Path
from tools.ab_next_stage import ROOT,read
from visuotactile.training_resources import atomic_json
out=ROOT/'frontend_adapt12501_local_learning_transition01.json';assert not out.exists();reg=read(ROOT/'frontend_adapt12501_learning_decision.json');assert reg['proceed']
assert read(ROOT/'sensor_takeover01_attempt01/learning_data_attempt01/project_exit.json')['children_reaped']
record=dict(pid=os.getpid(),started_utc=time.time(),max_gpu_owners=2,learning=[],formal_budget='same125train6val: frontend original EMA continues8passes/504optimizer+EMA steps; rebuild131matched nominal histories; inherited original rear frozen and common centerMLP initialization60passes/10852updates,unitweight,frozen197traininginputcache,repaired estimator; actual executed labels',final_test_opened=False);atomic_json(out,record)
children=[]
for row in read(ROOT/'frontend_adapt12501_local_jobs_attempt01.json'):
 log=(ROOT/'staging'/f"{Path(row['root']).name}.owner.log").open('x');cmd=[sys.executable,'-m','tools.tight_project','train','--job',row['job']];child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 row.update(owner_pid=child.pid,command=cmd,started_utc=time.time());record['learning'].append(row);children.append((child,log,row));atomic_json(out,record)
log=(ROOT/'staging/frontend_adapt12501_local_evaluation_attempt01.log').open('x');transition=subprocess.Popen([sys.executable,str(ROOT/'staging/frontend_adapt12501/advance_learning_eval.py')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True);record['evaluation_transition_pid']=transition.pid;atomic_json(out,record)
for child,stream,row in children:
 code=child.wait();stream.close();row.update(exit_code=code,finished_utc=time.time());atomic_json(out,record)
 if code:record['learning_failure_preserved']=True;atomic_json(out,record)
code=transition.wait();log.close();record.update(evaluation_exit_code=code,finished_utc=time.time());atomic_json(out,record);sys.exit(code)
