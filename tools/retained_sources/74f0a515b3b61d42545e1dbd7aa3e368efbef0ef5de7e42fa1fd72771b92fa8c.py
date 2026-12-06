"""Install one reviewed gate after all current owners close and a recorded decision."""
import shutil,time,json
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
stage=ROOT/'staging/reliable_gate';audit=read(ROOT/'sensor_target_r04_audit_v1/summary.json');decision=read(ROOT/'reliable_local_r04_learning_decision.json')
assert audit['complete'] and audit['all_attempts_reaped'] and decision['proceed']
assert decision['closed_audit_sha256']==sha256(ROOT/'sensor_target_r04_audit_v1/summary.json')
assert decision['training_targets']=='original_executed_labels' and decision['final_test_opened'] is False
assert read(stage/'cpu_checks.json')['passed']
for row in read(ROOT/'sensor_target_r04_eval_transition01.json')['attempts']:assert read(Path(row['root'])/'project_exit.json')['children_reaped']
for proc in Path('/proc').iterdir():
 if not proc.name.isdigit():continue
 try:argv=(proc/'cmdline').read_bytes().split(b'\0')
 except (FileNotFoundError,PermissionError,ProcessLookupError):continue
 assert not (b'tools.tight_project' in argv and any(b'ab_next_stage_20261203' in x for x in argv)),proc
pairs={'local_feedback_adapter.py':'visuotactile/local_feedback_adapter.py','ab_local_feedback.py':'tools/ab_local_feedback.py'}
for name,target in pairs.items():
 assert sha256(PROJECT/target)==sha256(stage/('original_'+name)),target
 compile((stage/name).read_text(),name,'exec')
backup=stage/'installation_backup';backup.mkdir(exist_ok=False);rows=[]
for name,target in pairs.items():
 p=PROJECT/target;before=sha256(p);shutil.copy2(p,backup/name);shutil.copy2(stage/name,p);rows.append(dict(path=target,before_sha256=before,after_sha256=sha256(p)))
atomic_json(ROOT/'reliable_gate_installation.json',dict(installed=True,utc=time.time(),rows=rows,prior_owners_reaped=True,formal_updates=0,new_physics=0))
print(json.dumps(rows))
