"""Install after complete fresh16 closure and real CPU contract checks."""
import json,shutil,time
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
summary=read(ROOT/'fresh_development16_20261204_01/audit_v1/summary.json')
assert summary['complete'] and summary['all_attempts_reaped'] and not summary['final_test_opened']
checks=read(ROOT/'sensor_target_cpu_checks.json');assert checks['passed']
for row in read(ROOT/'fresh_development16_20261204_01/transition.json')['attempts']:
 assert read(Path(row['root'])/'project_exit.json')['children_reaped']
for proc in Path('/proc').iterdir():
 if not proc.name.isdigit():continue
 try:argv=(proc/'cmdline').read_bytes().split(b'\0')
 except (FileNotFoundError,PermissionError,ProcessLookupError):continue
 assert not (b'tools.tight_project' in argv and any(v in argv for v in (b'train',b'evaluate',b'dagger'))),(proc,argv)
stage=ROOT/'staging/sensor_target_integration'
targets={'anchor_continue.py':'visuotactile/anchor_continue.py','ab_local_feedback.py':'tools/ab_local_feedback.py',
 'tight_project.py':'tools/tight_project.py','sensor_target_supervision.py':'visuotactile/sensor_target_supervision.py',
 'ab_sensor_targets.py':'tools/ab_sensor_targets.py'}
for name,target in targets.items():
 p=PROJECT/target
 if p.exists():assert sha256(p)==sha256(stage/('original_'+name)),target
 else:assert not (stage/('original_'+name)).exists()
assert sha256(stage/'sensor_target_supervision.py')==checks['module_sha256']
decision=dict(utc=time.time(),proceed=True,closed_fresh16_sha256=sha256(ROOT/'fresh_development16_20261204_01/audit_v1/summary.json'),
 fresh16=[{k:r[k] for k in ('key','confirmed_success','opportunities','legal_complete','technical_unknown')} for r in summary['summaries']],
 rationale='Fresh16 A local2/16 vs parent1/16, B local3/16 vs parent1/16; no reliable promotion. Recurrent local architecture adds no reliable benefit. Original noisy/delayed teacher inputs differ from currently available sensor histories. Test explicit sensor-consistent target learning with the same simpler center head and original mask.',
 formal_budget=dict(epochs=60,updates=9311,unexecuted_target_population=22422,gate_positive_population=15766,max_gpu_owners=2),
 reference={r:str(ROOT/f'center_local_r04_eval_{r}_e60_attempt01') for r in 'AB'},
 teacher_supervision='unexecuted_sensor_conditioned_teacher_on_original_executed_mask',
 changes=['offline target source now current sensor-conditioned teacher','random action delay removed from new deterministic targets'],
 unchanged=['original110train6validation and masks','original executed labels retained separately','center architecture and all initial tensors','original frozen complete parent pair','affines,nominal,sensor estimator,DDIM16,H/K and executor','original validation labels'],
 selection='Fixed epoch60; opened old8/fresh8 complete autonomous development, no final selection yet',
 final_test_opened=False,teacher_at_inference=False,original_cache_rewrites=0)
atomic_json(ROOT/'sensor_target_r04_learning_decision.json',decision)
backup=ROOT/'staging/sensor_target_installation_backup';backup.mkdir(exist_ok=False);rows=[]
for name,target in targets.items():
 p=PROJECT/target;before=sha256(p) if p.exists() else None
 if p.exists():shutil.copy2(p,backup/name)
 shutil.copy2(stage/name,p);rows.append(dict(target=target,before_sha256=before,after_sha256=sha256(p)))
atomic_json(ROOT/'sensor_target_installation.json',dict(installed=True,utc=time.time(),rows=rows,scientific_owners_active=0,formal_updates=0,new_physics=0))
print(json.dumps(rows))
