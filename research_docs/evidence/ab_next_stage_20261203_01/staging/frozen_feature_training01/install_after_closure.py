"""Install the optional cache only after a separately made complete-result decision."""
import shutil,time
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
stage=ROOT/'staging/frozen_feature_training01';patch=ROOT/'staging/sensor_takeover01/frozen_feature_patch'
assert read(ROOT/'frozen_feature_training01_learning_decision.json')['proceed']
complete=read(ROOT/'sensor_suffix_weight01_local_audit_v1/summary.json')
assert complete['complete'] and complete['all_attempts_reaped']
gate_root=ROOT/'sensor_takeover01_feature_gpu_gate01';assert read(gate_root/'project_exit.json')['children_reaped'] and read(gate_root/'result.json')['passed']
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:argv=(p/'cmdline').read_bytes().split(b'\0')
 except (FileNotFoundError,PermissionError,ProcessLookupError):continue
 assert not (b'tools.tight_project' in argv and any(b'ab_next_stage_20261203' in x for x in argv)),p
manifest=read(patch/'manifest.json');anchor=PROJECT/'visuotactile/anchor_continue.py';module=PROJECT/'visuotactile/frozen_local_feature_cache.py';wrapper=PROJECT/'tools/ab_frozen_feature_training.py'
assert sha256(anchor)==manifest['source_sha256'] and not module.exists() and not wrapper.exists()
assert sha256(patch/'anchor_continue.py')==manifest['patched_sha256']
assert sha256(patch/'frozen_local_feature_cache.py')==manifest['new_module_sha256']
assert sha256(patch/'frozen_local_feature_cache.py')==sha256(ROOT/'staging/sensor_takeover01/frozen_local_feature_cache_candidate.py')
reg=read(gate_root/'registration.json');assert reg['source_sha256'][str(ROOT/'staging/sensor_takeover01/frozen_local_feature_cache_candidate.py')]==manifest['new_module_sha256']
entry=PROJECT/'tools/tight_project.py';before=entry.read_text();assert 'ab_frozen_feature_training' not in before
text=before.replace('ENTRIES = {\n','ENTRIES = {\n    "ab_frozen_feature_training": ("train", "tools.ab_frozen_feature_training", []),\n');compile(text,str(entry),'exec')
backup=stage/'installation_backup';backup.mkdir(exist_ok=False)
shutil.copy2(anchor,backup/'anchor_continue.py');shutil.copy2(entry,backup/'tight_project.py')
for src,dest in [(patch/'anchor_continue.py',anchor),(patch/'frozen_local_feature_cache.py',module),(stage/'ab_frozen_feature_training.py',wrapper)]:
 compile(src.read_text(),str(dest),'exec');shutil.copy2(src,dest)
entry.write_text(text)
atomic_json(ROOT/'frozen_feature_training01_source_installation.json',dict(installed=True,utc=time.time(),source_sha256={str(p):sha256(p) for p in [anchor,module,wrapper,entry]},previous_sha256={str(p):sha256(p) for p in backup.glob('*')},cuda_gate_sha256=sha256(gate_root/'result.json'),opt_in_only=True,inference_changed=False,formal_updates=0,physics=0))
