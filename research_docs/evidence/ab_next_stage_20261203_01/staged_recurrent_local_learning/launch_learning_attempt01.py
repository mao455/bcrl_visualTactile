"""Run two registered matched-estimator local learners, then automatically audit/evaluate."""
import os,subprocess,sys,time
from pathlib import Path
from tools.ab_next_stage import ROOT,read
from visuotactile.training_resources import atomic_json
out=ROOT/'recurrent_local_r04_learning_transition01.json';assert not out.exists();reg=read(ROOT/'recurrent_local_r04_learning_decision.json');assert reg['proceed']
assert read(ROOT/'shadow_prefix_r04_eval_transition01.json')['finished_utc']
for row in read(ROOT/'shadow_prefix_r04_eval_transition01.json')['attempts']:assert read(Path(row['root'])/'project_exit.json')['children_reaped']
record=dict(pid=os.getpid(),started_utc=time.time(),max_gpu_owners=2,learning=[],formal_budget='Same110train6val,60completepasses,9311updates,original frozen parents, same repaired-estimator cache, same center gate, learned128GRU local geometry/proprio state,full current-parameter prefix replay,no frozen-state reuse',final_test_opened=False);atomic_json(out,record)
children=[]
for row in read(ROOT/'recurrent_local_r04_jobs_attempt01.json'):
 log=(ROOT/'staging'/f"{Path(row['root']).name}.owner.log").open('x');cmd=[sys.executable,'-m','tools.tight_project','train','--job',row['job']];child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 row.update(owner_pid=child.pid,command=cmd,started_utc=time.time());record['learning'].append(row);children.append((child,log,row));atomic_json(out,record)
log=(ROOT/'staging/recurrent_local_r04_evaluation_attempt01.log').open('x');transition=subprocess.Popen([sys.executable,str(ROOT/'staging/recurrent_local_learning/advance_learning_eval.py')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True);record['evaluation_transition_pid']=transition.pid;atomic_json(out,record)
for child,stream,row in children:
 code=child.wait();stream.close();row.update(exit_code=code,finished_utc=time.time());atomic_json(out,record)
 if code:record['learning_failure_preserved']=True;atomic_json(out,record)
code=transition.wait();log.close();record.update(evaluation_exit_code=code,finished_utc=time.time());atomic_json(out,record);sys.exit(code)
