"""Install only the already-tested staged cache change after all prior owners close."""
import json,shutil,subprocess,time
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
for role in 'AB':
 for name in [f'front_geometry_{role}_e60_attempt01',f'front_geometry_eval_{role}_e60_attempt01']:
  assert read(ROOT/name/'project_exit.json')['children_reaped']
assert read(ROOT/'front_geometry_learning_to_eval.json').get('finished_utc')
stage=ROOT/'staging/matched_offline';binding=read(stage/'bindings.json');regression=read(stage/'regression.json')
assert regression['passed']
for relative,digest in binding['original_sources'].items():
 assert sha256(PROJECT/relative)==digest
 assert sha256(stage/relative)==regression['implementation'][Path(relative).stem]
for relative in binding['original_sources']:shutil.copy2(stage/relative,PROJECT/relative)
for name in ['ab_nominal_prefix_gate.py','ab_matched_cache_gate.py']:shutil.copy2(ROOT/'staging'/name,PROJECT/'tools'/name)
p=PROJECT/'tools/tight_project.py';s=p.read_text();anchor='ENTRIES = {\n'
assert s.count(anchor)==1 and 'ab_nominal_prefix_gate' not in s
s=s.replace(anchor,anchor+'    "ab_nominal_prefix_gate": ("prepare", "tools.ab_nominal_prefix_gate", []),\n    "ab_matched_cache_gate": ("prepare", "tools.ab_matched_cache_gate", []),\n');p.write_text(s)
for n in ['nominal_prefix_cuda_gate_attempt01','matched_cache_cuda_gate_attempt01']:
 root=ROOT/n;root.mkdir(exist_ok=False)
 session=read(ROOT/'session.json');session.update(resource_root=str(root),owned_worker_roots=[str(root)])
 atomic_json(root/'session.json',session)
 pairs={r:sha256(ROOT/f'front_geometry_{r}_e60_attempt01'/r/'training/milestone_epoch_60.pt') for r in 'AB'}
 atomic_json(root/'registration.json',dict(utc=time.time(),frontend_sha256=pairs,maximum_absolute_error=2e-5,
  physics_episodes=0,training_updates=0,reason='Same-CUDA replay resolves invalid cross-device seed assumption; complete-history batch cache gate before future acceleration',
  failed_cpu_comparison_retained=True,original_caches_read_only=True,
  source_sha256={str(p):sha256(p) for p in [PROJECT/'tools/ab_nominal_prefix_gate.py',PROJECT/'tools/ab_matched_cache_gate.py',PROJECT/'visuotactile/native_data.py',PROJECT/'visuotactile/offline_planning.py']},
  final_test_opened=False))
 entry='ab_nominal_prefix_gate' if n.startswith('nominal') else 'ab_matched_cache_gate'
 job=PROJECT/'configs/experiments/ab_next_stage_20261203'/f'{n}.json'
 atomic_json(job,dict(version='tight_project_job_v1',operation='prepare',resource_root=str(root),stages=[dict(entry=entry,args=[str(root)])]))
 print(json.dumps(dict(root=str(root),job=str(job))))
atomic_json(ROOT/'matched_cache_installation.json',dict(utc=time.time(),original=binding['original_sources'],installed={name:sha256(PROJECT/name) for name in binding['original_sources']},prior_regression=str(stage/'regression.json'),prior_owners_reaped=True))
