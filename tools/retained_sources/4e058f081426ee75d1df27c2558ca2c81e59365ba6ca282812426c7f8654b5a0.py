"""Install learned-geometry continuation only after both collection owners close."""
import json,shutil,time
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
parent=ROOT/'correction_round02_attempt01'
for role in 'AB':
 roots=list(parent.glob(f'collect_{role}_attempt*'))
 assert roots and sum((p/'project_complete.json').exists() for p in roots)==1
 for p in roots:assert read(p/'project_exit.json')['children_reaped']
stage=ROOT/'staging/geometry_continuation';binding=read(stage/'bindings.json');gate=read(stage/'actual_cpu_gate.json')
assert gate['passed'] and gate['implementation_sha256']==sha256(stage/'visuotactile/sensor_continuation.py')
for name,digest in binding['original'].items():assert sha256(PROJECT/name)==digest,name
files=list(binding['original'])+['visuotactile/sensor_continuation.py']
for name in files:shutil.copy2(stage/name,PROJECT/name)
for name in ['ab_correction_r02_learning.py','ab_geometry_continuation_gate.py']:
 shutil.copy2(ROOT/'staging'/name,PROJECT/'tools'/name)
p=PROJECT/'tools/tight_project.py';s=p.read_text();anchor='ENTRIES = {\n'
assert s.count(anchor)==1 and 'ab_correction_r02_aggregate' not in s and 'ab_geometry_continuation_gate' not in s
s=s.replace(anchor,anchor+'    "ab_correction_r02_aggregate": ("prepare", "tools.ab_correction_r02_learning", []),\n    "ab_geometry_continuation_gate": ("train", "tools.ab_geometry_continuation_gate", []),\n');p.write_text(s)
atomic_json(ROOT/'r02_learning_installation.json',dict(utc=time.time(),original=binding['original'],installed={n:sha256(PROJECT/n) for n in files},
 prior_collection_owners_reaped=True,cpu_tensor_gate=str(stage/'actual_cpu_gate.json'),cpu_tensor_gate_sha256=sha256(stage/'actual_cpu_gate.json'),
 scope='Actual learned front/rear tensors preserved; new cache must retain original estimates and normalization; GPU full-history update gate precedes formal learning',
 formal_updates_this_install=0,final_test_opened=False))
print(json.dumps(dict(installed=True,files=files)))
