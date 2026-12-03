import json,time,shutil
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
assert read(ROOT/'shadow_prefix_r04_audit_v1/summary.json')['complete']
assert read(ROOT/'recurrent_local_r04_learning_decision.json')['proceed']
for row in read(ROOT/'shadow_prefix_r04_eval_transition01.json')['attempts']:assert read(Path(row['root'])/'project_exit.json')['children_reaped']
stage=ROOT/'staging/recurrent_local';assert read(stage/'cpu_checks.json')['passed'] and read(stage/'zero_initial_learning_cpu.json')['passed']
for proc in Path('/proc').iterdir():
 if not proc.name.isdigit():continue
 try:argv=(proc/'cmdline').read_bytes().split(b'\0')
 except (FileNotFoundError,PermissionError,ProcessLookupError):continue
 assert not (b'tools.tight_project' in argv and any(v in argv for v in (b'train',b'evaluate',b'dagger'))),(proc,argv)
targets={'local_feedback_adapter.py':'visuotactile/local_feedback_adapter.py','native_dp.py':'visuotactile/models/native_dp.py','ab_local_feedback.py':'tools/ab_local_feedback.py','frozen_local_history.py':'visuotactile/frozen_local_history.py'}
for name,target in targets.items():assert sha256(PROJECT/target)==sha256(stage/('original_'+name)),target
backup=ROOT/'staging/recurrent_local_installation_backup';backup.mkdir(exist_ok=False);rows=[]
for name,target in targets.items():
 path=PROJECT/target;before=sha256(path);shutil.copy2(path,backup/name);shutil.copy2(stage/name,path);rows.append(dict(target=target,before_sha256=before,after_sha256=sha256(path),staged_sha256=sha256(stage/name)))
atomic_json(ROOT/'recurrent_local_installation.json',dict(installed=True,utc=time.time(),scientific_owners_active=0,rows=rows,formal_updates=0,physics_episodes=0,final_test_opened=False));print(json.dumps(rows))
