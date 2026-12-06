"""Explicit installation after completed R04 autonomous evidence, never a live hot edit."""
import shutil,time
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json

def main():
 stage=ROOT/'staging/rear_reinit_learning';assert read(stage/'cpu_gate.json')['passed'] and read(stage/'profile_cpu_gate.json')['passed']
 assert read(ROOT/'local_feedback_r04_audit_v1/summary.json')['complete']
 assert read(ROOT/'local_feedback_r04_fit_transition.json')['exit_code']==0
 for p in Path('/proc').iterdir():
  if not p.name.isdigit():continue
  try:argv=[x.decode() for x in (p/'cmdline').read_bytes().split(b'\0') if x]
  except (FileNotFoundError,ProcessLookupError,PermissionError):continue
  if '-m' in argv and argv[argv.index('-m')+1:argv.index('-m')+2]==['tools.tight_project'] and 'ab_next_stage_20261203' in ' '.join(argv):raise RuntimeError('Scientific owner still active: '+p.name)
 assert time.time()<read(ROOT/'session.json')['deadline']-4*3600
 original=read(stage/'source_bindings.json')['original_sources'];staged=read(stage/'staged_sources.json')
 for name,digest in original.items():assert sha256(PROJECT/name)==digest,name
 for name,digest in staged.items():
  assert sha256(stage/name)==digest;compile((stage/name).read_text(),name,'exec')
  if name not in original:assert not (PROJECT/name).exists(),name
 entry=PROJECT/'tools/tight_project.py';text=entry.read_text();assert text.count('ENTRIES = {\n')==1 and 'ab_rear_sensor_gate' not in text
 changed=text.replace('ENTRIES = {\n','ENTRIES = {\n    "ab_rear_sensor_gate": ("prepare", "tools.ab_rear_sensor_gate", []),\n    "ab_frozen_history_gate": ("prepare", "tools.ab_frozen_history_gate", []),\n');compile(changed,str(entry),'exec')
 gate=ROOT/'staging/rear_reinit/ab_rear_sensor_gate.py';compile(gate.read_text(),str(gate),'exec');assert not (PROJECT/'tools/ab_rear_sensor_gate.py').exists()
 backup=stage/'installation_backup_v1';backup.mkdir(exist_ok=False)
 for name in list(original)+['tools/tight_project.py']:
  p=backup/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(PROJECT/name,p)
 for name in staged:shutil.copy2(stage/name,PROJECT/name)
 shutil.copy2(gate,PROJECT/'tools/ab_rear_sensor_gate.py')
 history_gate=ROOT/'staging/frozen_history/ab_frozen_history_gate.py';compile(history_gate.read_text(),str(history_gate),'exec')
 assert not (PROJECT/'tools/ab_frozen_history_gate.py').exists();shutil.copy2(history_gate,PROJECT/'tools/ab_frozen_history_gate.py');entry.write_text(changed)
 installation=dict(utc=time.time(),original_sources=original,installed_sources={name:sha256(PROJECT/name) for name in list(staged)+['tools/ab_rear_sensor_gate.py','tools/ab_frozen_history_gate.py','tools/tight_project.py']},prior_scientific_owners_reaped=True,prior_fit_cpu_complete=True,physics_dispatched=False,gpu_gate_pending=True)
 atomic_json(ROOT/'rear_reinitialize_r04_installation.json',installation)
 out=ROOT/'rear_reinitialize_gate_r04_attempt01';out.mkdir(exist_ok=False);session=read(ROOT/'session.json');session.update(resource_root=str(out),owned_worker_roots=[str(out)]);atomic_json(out/'session.json',session)
 models={};data={}
 for role in 'AB':
  r=ROOT/f'local_feedback_r04_{role}_e60_attempt01';audit=read(ROOT/f'local_feedback_r04_{role}_final_audit.json');assert audit['final'] and read(r/'project_exit.json')['children_reaped']
  models[role]=dict(backend=audit['checkpoint'],backend_sha256=audit['checkpoint_sha256']);data[role]=str(r/role/'backend'/role/'state_data/data.json')
 source={str(p):sha256(p) for folder in ['tools','visuotactile'] for p in sorted((PROJECT/folder).rglob('*.py'))}
 atomic_json(out/'registration.json',dict(utc=time.time(),models=models,source_data=data,source_data_sha256={r:sha256(p) for r,p in data.items()},extension=read(ROOT/'sensor_geometry_reinitialize_r04_v1/registration.json')['estimator_extension'],source_sha256=source,physics_episodes=0,formal_model_updates=0))
 job=PROJECT/'configs/experiments/ab_next_stage_20261203/rear_reinitialize_gate_r04_attempt01.json';atomic_json(job,dict(version='tight_project_job_v1',operation='prepare',resource_root=str(out),stages=[dict(entry='ab_rear_sensor_gate',args=['--output',str(out)])]))
 history_out=ROOT/'frozen_history_gpu_window01';history_out.mkdir(exist_ok=False)
 history_session=read(ROOT/'session.json');history_session.update(resource_root=str(history_out),owned_worker_roots=[str(history_out)]);atomic_json(history_out/'session.json',history_session)
 history_script=ROOT/'staging/frozen_history/check_window.py'
 atomic_json(history_out/'registration.json',dict(utc=time.time(),source_sha256=source,gate_script=str(history_script),gate_script_sha256=sha256(history_script),staged_history_sources_sha256={str(ROOT/'staging/frozen_history'/p):d for p,d in read(ROOT/'staging/frozen_history/source_bindings.json')['staged'].items()},actual_four_training_sources=True,formal_training_updates=0,new_physics=0))
 history_job=PROJECT/'configs/experiments/ab_next_stage_20261203/frozen_history_gpu_window01.json';atomic_json(history_job,dict(version='tight_project_job_v1',operation='prepare',resource_root=str(history_out),stages=[dict(entry='ab_frozen_history_gate',args=['--output',str(history_out)])]))
 print(str(job));print(str(history_job))
if __name__=='__main__':main()
