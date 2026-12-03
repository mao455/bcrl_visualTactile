"""Install reviewed local-feedback implementation only after all evaluation owners exit."""
import json,shutil,time
from pathlib import Path
import psutil
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
stage=ROOT/'staging/local_feedback';binding=read(stage/'installation_bindings.json')
assert read(ROOT/'frozen_rear_comparison.json')['complete']
assert read(ROOT/'frozen_rear_eval_transition.json').get('finished_utc')
for row in read(ROOT/'frozen_rear_eval_transition.json')['attempts']:
 assert read(Path(row['root'])/'project_exit.json')['children_reaped']
for proc in psutil.process_iter(['pid','cmdline']):
 cmd=proc.info['cmdline'] or []
 if 'tools.tight_project' in cmd and any(str(ROOT) in arg for arg in cmd):raise RuntimeError(f'Owned GPU owner still active: {proc.pid}')
for name,digest in binding['production'].items():assert sha256(PROJECT/name)==digest,name
for name,digest in binding['staged'].items():assert sha256(stage/name)==digest,name
assert read(stage/'cpu_gate.json')['passed']
backups=stage/'production_before';backups.mkdir(exist_ok=False)
for name in binding['production']:
 dest=backups/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(PROJECT/name,dest)
installed=['visuotactile/local_feedback_adapter.py','visuotactile/models/native_dp.py','visuotactile/anchor_continue.py','tools/ab_local_feedback.py','tests/test_local_feedback_adapter.py']
for name in installed:shutil.copy2(stage/name,PROJECT/name)
p=PROJECT/'tools/tight_project.py';s=p.read_text();key='    "ab_frozen_rear": ("train", "tools.ab_frozen_rear", []),'
assert s.count(key)==1;s=s.replace(key,'    "ab_local_feedback": ("train", "tools.ab_local_feedback", []),\n'+key);p.write_text(s)
installed.append('tools/tight_project.py')
atomic_json(stage/'installed.json',dict(utc=time.time(),old_binding_sha256=sha256(stage/'installation_bindings.json'),
 all_previous_owners_reaped=True,installed={name:sha256(PROJECT/name) for name in installed},historical_weights_modified=False))
print(json.dumps(dict(installed=installed)))
