import json,time,shutil,subprocess
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
assert read(ROOT/'center_local_r04_audit_v1/summary.json')['complete']
for row in read(ROOT/'center_local_r04_eval_transition01.json')['attempts']:
 assert read(Path(row['root'])/'project_exit.json')['children_reaped']
for proc in Path('/proc').iterdir():
 if not proc.name.isdigit():continue
 try:argv=(proc/'cmdline').read_bytes().split(b'\0')
 except (FileNotFoundError,PermissionError,ProcessLookupError):continue
 assert not (b'tools.tight_project' in argv and any(v in argv for v in (b'train',b'evaluate',b'dagger'))),(proc,argv)
stage=ROOT/'staging/history_local';targets={'local_feedback_adapter.py':'visuotactile/local_feedback_adapter.py','native_dp.py':'visuotactile/models/native_dp.py','ab_local_feedback.py':'tools/ab_local_feedback.py'}
for name,target in targets.items():assert sha256(PROJECT/target)==sha256(stage/('original_'+name)),target
atomic_json(ROOT/'history_local_r04_learning_decision.json',dict(utc=time.time(),proceed=True,evidence=[str(ROOT/x) for x in ['center_local_r04_audit_v1/summary.json','expert_temporal_dependence_v1.json','geometry_history_probe_v1.json']],rationale='Center-gate actual32development opportunities did not improve total success over matched keypoint-gate; fixed observed lag1/6/12 geometry is a bounded learning hypothesis supported only by teacher history sensitivity and modest fixed-ridge validation improvement. Neither is causal proof or autonomous gain.',budget=dict(train=110,validation=6,epochs=60,optimizer_updates_per_role=9311,max_gpu_owners=2),development=[291203000,291203007,291204000,291204007],initialization='Same original frozen complete parents and all common local-head initial tensors; extra159input columns zero initialized',selection='Fixed epoch60; complete32development then decision',final_test_opened=False))
backup=ROOT/'staging/history_installation_backup';backup.mkdir(exist_ok=False);rows=[]
for name,target in targets.items():
 path=PROJECT/target;before=sha256(path);shutil.copy2(path,backup/name);shutil.copy2(stage/name,path)
 rows.append(dict(target=target,before_sha256=before,after_sha256=sha256(path),staged_sha256=sha256(stage/name)))
atomic_json(ROOT/'history_local_installation.json',dict(installed=True,utc=time.time(),scientific_owners_active=0,rows=rows,formal_updates=0,physics_episodes=0,final_test_opened=False))
print(json.dumps(rows))
