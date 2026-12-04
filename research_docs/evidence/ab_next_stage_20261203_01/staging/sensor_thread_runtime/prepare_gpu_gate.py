"""Register an isolated performance check only after current science closes."""
import time,shutil
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
stage=ROOT/'staging/sensor_thread_runtime';summary=read(ROOT/'reliable_local_r04_audit_v1/summary.json')
assert summary['complete'] and summary['all_attempts_reaped']
assert read(ROOT/'sensor_lane_executor_cpu_gate01/result.json')['passed']
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:argv=(p/'cmdline').read_bytes().split(b'\0')
 except (FileNotFoundError,PermissionError,ProcessLookupError):continue
 assert not (b'tools.tight_project' in argv and any(b'ab_next_stage_20261203' in x for x in argv)),p
out=ROOT/'sensor_thread_gpu_gate01';assert not out.exists()
wrapper=PROJECT/'tools/ab_sensor_thread_gate.py';assert not wrapper.exists()
wrapper_text='''"""Execute the registered isolated scheduling gate through the unified owner."""
import argparse,runpy,sys
from pathlib import Path
from tools.ab_next_stage import read
from visuotactile.compact import sha256
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();reg=read(a.output/'registration.json');script=Path(reg['gate_script']);assert sha256(script)==reg['gate_script_sha256'];sys.argv=[str(script),'--output',str(a.output)];runpy.run_path(str(script),run_name='__main__')
'''
compile(wrapper_text,str(wrapper),'exec')
entry=PROJECT/'tools/tight_project.py';before=entry.read_text();assert 'ab_sensor_thread_gate' not in before
changed=before.replace('ENTRIES = {\n','ENTRIES = {\n    "ab_sensor_thread_gate": ("prepare", "tools.ab_sensor_thread_gate", []),\n');assert changed!=before
backup=stage/'installation_backup';backup.mkdir(exist_ok=False);shutil.copy2(entry,backup/'tight_project.py')
wrapper.write_text(wrapper_text);entry.write_text(changed)
out.mkdir();session=read(ROOT/'session.json');session.update(resource_root=str(out),owned_worker_roots=[str(out)]);atomic_json(out/'session.json',session)
models={};data={}
for role in 'AB':
 root=ROOT/f'center_local_r04_{role}_e60_attempt01';a=read(ROOT/f'center_local_r04_{role}_final_audit.json');assert read(root/'project_exit.json')['children_reaped']
 models[role]=dict(backend=a['checkpoint'],backend_sha256=a['checkpoint_sha256']);data[role]=str(root/role/'backend'/role/'state_data/data.json')
source={str(p):sha256(p) for folder in ['tools','visuotactile'] for p in sorted((PROJECT/folder).rglob('*.py'))}
source.update({str(p):sha256(p) for p in stage.glob('*.py')});cache=ROOT/'sensor_geometry_reinitialize_r04_v1'
atomic_json(out/'registration.json',dict(utc=time.time(),models=models,source_data=data,source_data_sha256={r:sha256(p) for r,p in data.items()},identities=['r04_A_291204100','r01_B_291203100'],ticks=595,expected_cache_root=str(cache),expected_cache_completion_sha256=sha256(cache/'complete.json'),source_sha256=source,gate_script=str(stage/'gate_gpu.py'),gate_script_sha256=sha256(stage/'gate_gpu.py'),physics_episodes=0,formal_updates=0,production_sensor_scheduling_changed=False))
job=PROJECT/'configs/experiments/ab_next_stage_20261203/sensor_thread_gpu_gate01.json';atomic_json(job,dict(version='tight_project_job_v1',operation='prepare',resource_root=str(out),stages=[dict(entry='ab_sensor_thread_gate',args=['--output',str(out)])]))
atomic_json(ROOT/'sensor_thread_gpu_gate_installation.json',dict(utc=time.time(),entry_before=sha256(backup/'tight_project.py'),entry_after=sha256(entry),wrapper_sha256=sha256(wrapper),runtime_installed=False,job=str(job)))
print(job)
