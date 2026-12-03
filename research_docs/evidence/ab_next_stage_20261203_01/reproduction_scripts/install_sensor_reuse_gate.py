"""Install an optional reuse path only after the complete baseline evaluation closes."""
import shutil,time,json
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
assert read(ROOT/'dual_geometry_training_complete.json')['complete']
assert read(ROOT/'dual_geometry_online_geometry_audit.json')['dual_front_rear_all_actual_conditions_exact']
for role in 'AB':
 for root in ROOT.glob(f'dual_geometry_eval_{role}_e60_attempt*'):
  assert read(root/'project_exit.json')['children_reaped']
stage=ROOT/'staging/sensor_reuse';binding=read(stage/'bindings.json')
assert read(stage/'actual_cpu_gate.json')['passed']
for relative,digest in binding['original'].items():assert sha256(PROJECT/relative)==digest
for relative,digest in binding['staged'].items():assert sha256(stage/relative)==digest
for relative in binding['staged']:shutil.copy2(stage/relative,PROJECT/relative)
shutil.copy2(ROOT/'staging/ab_sensor_reuse_gate.py',PROJECT/'tools/ab_sensor_reuse_gate.py')
p=PROJECT/'tools/tight_project.py';text=p.read_text();anchor='ENTRIES = {\n'
assert text.count(anchor)==1 and 'ab_sensor_reuse_gate' not in text
p.write_text(text.replace(anchor,anchor+'    "ab_sensor_reuse_gate": ("prepare", "tools.ab_sensor_reuse_gate", []),\n'))
root=ROOT/'sensor_reuse_cuda_gate_attempt01';root.mkdir(exist_ok=False)
session=read(ROOT/'session.json');session.update(resource_root=str(root),owned_worker_roots=[str(root)])
atomic_json(root/'session.json',session)
atomic_json(root/'registration.json',dict(utc=time.time(),backend_sha256={r:sha256(ROOT/f'dual_geometry_{r}_rear60_attempt01'/r/'training/comparison_epoch_60.pt') for r in 'AB'},
 source_sha256={str(PROJECT/k):sha256(PROJECT/k) for k in binding['staged']},physics_episodes=0,training_updates=0,
 gate='Actual complete GPU controllers on two real25-frame training prefixes; zero command and recurrent/plan/RNG difference required',
 original_cpu_gate_sha256=sha256(stage/'actual_cpu_gate.json'),final_test_opened=False))
job=PROJECT/'configs/experiments/ab_next_stage_20261203'/f'{root.name}.json'
atomic_json(job,dict(version='tight_project_job_v1',operation='prepare',resource_root=str(root),stages=[dict(entry='ab_sensor_reuse_gate',args=[str(root)])]))
atomic_json(ROOT/'sensor_reuse_installation.json',dict(utc=time.time(),original=binding['original'],installed=binding['staged'],prior_evaluation_owners_reaped=True,default_unchanged=True))
print(json.dumps(dict(job=str(job))))
