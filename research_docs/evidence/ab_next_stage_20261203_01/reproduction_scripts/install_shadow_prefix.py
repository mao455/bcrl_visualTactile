import json,time,shutil
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.local_feedback_adapter import CENTER_PROFILE
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
assert read(ROOT/'history_local_r04_audit_v1/summary.json')['complete']
for row in read(ROOT/'history_local_r04_eval_transition01.json')['attempts']:assert read(Path(row['root'])/'project_exit.json')['children_reaped']
assert read(ROOT/'staging/shadow_supervision/cpu_checks.json')['passed'];assert read(ROOT/'shadow_prefix_teacher_replay_v1.json')['complete']
for proc in Path('/proc').iterdir():
 if not proc.name.isdigit():continue
 try:argv=(proc/'cmdline').read_bytes().split(b'\0')
 except (FileNotFoundError,PermissionError,ProcessLookupError):continue
 assert not (b'tools.tight_project' in argv and any(v in argv for v in (b'train',b'evaluate',b'dagger'))),(proc,argv)
stage=ROOT/'staging/shadow_supervision';targets={'shadow_supervision.py':'visuotactile/shadow_supervision.py','anchor_continue.py':'visuotactile/anchor_continue.py','ab_local_feedback.py':'tools/ab_local_feedback.py','ab_shadow_supervision.py':'tools/ab_shadow_supervision.py','tight_project.py':'tools/tight_project.py'}
for name,target in targets.items():
 if (PROJECT/target).exists():assert sha256(PROJECT/target)==sha256(stage/('original_'+name)),target
 else:assert not (stage/('original_'+name)).exists()
decision=dict(utc=time.time(),proceed=True,adapter_profile_by_role={role:CENTER_PROFILE for role in 'AB'},reference_eval_by_role={role:str(ROOT/f'center_local_r04_eval_{role}_e60_attempt01') for role in 'AB'},rationale='Complete history32development: A2/16same total with changed success families, B2/16versus center3/16; no reliable temporal-feature benefit. Retain simpler current-geometry center head for both. Actual recorded training prefixes show reliable near-hole teacher disagreement without supervised labels. Test explicit unexecuted teacher suggestions with fixed9311updates against completed center controls; no claim these suggestions were executed or rescued.',budget=dict(optimizer_updates=9311,max_epochs=60,boundary=dict(epoch=59,next_group=32),old_executed_labels=22422,unexecuted_suggestions=1360,total_supervised=23782,gate_positive=17126,expected_exposure='58-59 distinct updates per included tick versus control60',max_gpu_owners=2),inference='Same student-only complete A H24K6/B H12K3,DDIM16,original affines,estimator and execution',final_test_opened=False)
atomic_json(ROOT/'shadow_prefix_r04_learning_decision.json',decision)
backup=ROOT/'staging/shadow_prefix_installation_backup';backup.mkdir(exist_ok=False);rows=[]
for name,target in targets.items():
 path=PROJECT/target;before=sha256(path) if path.exists() else None
 if path.exists():shutil.copy2(path,backup/name)
 shutil.copy2(stage/name,path);rows.append(dict(target=target,before_sha256=before,after_sha256=sha256(path),staged_sha256=sha256(stage/name)))
atomic_json(ROOT/'shadow_prefix_installation.json',dict(installed=True,utc=time.time(),scientific_owners_active=0,rows=rows,formal_updates=0,physics_episodes=0,final_test_opened=False));print(json.dumps(rows))
