"""Install only the registered loss weighting between scientific owners."""
import shutil,time
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
stage=ROOT/'staging/sensor_suffix_weight01';decision=read(ROOT/'sensor_suffix_weight01_learning_decision.json')
assert decision['proceed'] and read(stage/'actual_check.json')['passed']
assert read(ROOT/'sensor_takeover01_feature_gpu_gate01/project_exit.json')['children_reaped']
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:argv=(p/'cmdline').read_bytes().split(b'\0')
 except (FileNotFoundError,PermissionError,ProcessLookupError):continue
 assert not (b'tools.tight_project' in argv and any(b'ab_next_stage_20261203' in x for x in argv)),p
binding=read(stage/'source_manifest.json');target=Path(binding['target']);candidate=stage/'fresh_recovery.py'
assert sha256(target)==binding['original_sha256'] and sha256(candidate)==binding['staged_sha256']
entry=PROJECT/'tools/tight_project.py';before=entry.read_text();assert 'ab_sensor_suffix_weight' not in before
wrapper=PROJECT/'tools/ab_sensor_suffix_weight.py';assert not wrapper.exists()
text=before.replace('ENTRIES = {\n','ENTRIES = {\n    "ab_sensor_suffix_weight": ("train", "tools.ab_sensor_suffix_weight", []),\n')
compile(text,str(entry),'exec')
for p in [candidate,stage/'ab_sensor_suffix_weight.py']:compile(p.read_text(),str(p),'exec')
backup=stage/'installation_backup';backup.mkdir(exist_ok=False)
shutil.copy2(target,backup/'fresh_recovery.py');shutil.copy2(entry,backup/'tight_project.py')
shutil.copy2(candidate,target);shutil.copy2(stage/'ab_sensor_suffix_weight.py',wrapper);entry.write_text(text)
atomic_json(ROOT/'sensor_suffix_weight01_source_installation.json',dict(installed=True,utc=time.time(),decision_sha256=sha256(ROOT/'sensor_suffix_weight01_learning_decision.json'),source_sha256={str(p):sha256(p) for p in [target,wrapper,entry]},original_sha256={str(p):sha256(p) for p in backup.glob('*')},frozen_feature_cache_installed=False,formal_updates=0,physics=0))
print('installed registered loss weighting only')
