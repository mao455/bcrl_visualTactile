"""Register a finite staged CUDA gate after both autonomous owners close."""
import time
from pathlib import Path
from tools.ab_next_stage import ROOT, PROJECT, read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
stage=ROOT/'staging/sensor_takeover01'
summary=read(ROOT/'sensor_takeover01_local_audit_v1/summary.json')
assert summary['complete'] and summary['all_attempts_reaped']
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:argv=(p/'cmdline').read_bytes().split(b'\0')
 except (FileNotFoundError,PermissionError,ProcessLookupError):continue
 assert not (b'tools.tight_project' in argv and any(b'ab_next_stage_20261203' in x for x in argv)),p
out=ROOT/'sensor_takeover01_feature_gpu_gate01';out.mkdir(exist_ok=False)
session=read(ROOT/'session.json');session.update(resource_root=str(out),owned_worker_roots=[str(out)])
atomic_json(out/'session.json',session)
script=stage/'feature_gpu_gate.py'
source={str(p):sha256(p) for folder in ['tools','visuotactile'] for p in sorted((PROJECT/folder).rglob('*.py'))}
source.update({str(p):sha256(p) for p in [script,stage/'frozen_local_feature_cache_candidate.py']})
atomic_json(out/'registration.json',dict(utc=time.time(),gate_script=str(script),gate_script_sha256=sha256(script),source_sha256=source,
 acceptance=dict(command_atol_rad=2e-5,raw_atol=2e-4,loss_atol=2e-5,finite_gradients_parameters=True,receipt_counts_equal=True),
 scope='Per-source full frozen input replay versus four-lane chunks, six temporary native128 updates each; timing includes cache build separately. No formal policy update or physics.',
 formal_updates=0,physics_episodes=0,runtime_installed=False))
job=PROJECT/'configs/experiments/ab_next_stage_20261203/sensor_takeover01_feature_gpu_gate01.json'
atomic_json(job,dict(version='tight_project_job_v1',operation='prepare',resource_root=str(out),stages=[dict(entry='ab_sensor_thread_gate',args=['--output',str(out)])]))
print(job)
