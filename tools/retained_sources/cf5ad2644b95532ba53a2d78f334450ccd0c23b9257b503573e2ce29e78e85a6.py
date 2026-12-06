"""Install the validated training execution optimization after all gate owners close."""
import shutil,time
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json

def main():
 stage=ROOT/'staging/frozen_history';bindings=read(stage/'source_bindings.json')
 for gate in ['frozen_history_gpu_window01','rear_reinitialize_gate_r04_attempt02']:
  assert read(ROOT/gate/'result.json')['passed'] and read(ROOT/gate/'project_exit.json')['children_reaped']
 for p in Path('/proc').iterdir():
  if not p.name.isdigit():continue
  try:argv=[x.decode() for x in (p/'cmdline').read_bytes().split(b'\0') if x]
  except (FileNotFoundError,ProcessLookupError,PermissionError):continue
  if '-m' in argv and argv[argv.index('-m')+1:argv.index('-m')+2]==['tools.tight_project'] and 'ab_next_stage_20261203' in ' '.join(argv):raise RuntimeError('Scientific owner still active: '+p.name)
 gpu_registration=read(ROOT/'frozen_history_gpu_window01/registration.json')
 for path,digest in gpu_registration['staged_history_sources_sha256'].items():assert sha256(path)==digest,path
 for path,digest in bindings['original'].items():assert sha256(PROJECT/path)==digest,path
 for path,digest in bindings['staged'].items():assert sha256(stage/path)==digest;compile((stage/path).read_text(),path,'exec')
 helper=ROOT/'staging/rear_reinit_learning/ab_reinitialized_local.py';compile(helper.read_text(),str(helper),'exec');assert not (PROJECT/'tools/ab_reinitialized_local.py').exists()
 entry=PROJECT/'tools/tight_project.py';text=entry.read_text();assert text.count('ENTRIES = {\n')==1 and 'ab_reinitialized_local' not in text
 changed=text.replace('ENTRIES = {\n','ENTRIES = {\n    "ab_reinitialized_local": ("train", "tools.ab_reinitialized_local", []),\n');compile(changed,str(entry),'exec')
 backup=stage/'installation_backup_v1';backup.mkdir(exist_ok=False)
 for path in list(bindings['original'])+['tools/tight_project.py']:
  p=backup/path;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(PROJECT/path,p)
 for path in bindings['staged']:shutil.copy2(stage/path,PROJECT/path)
 shutil.copy2(helper,PROJECT/'tools/ab_reinitialized_local.py');entry.write_text(changed)
 atomic_json(ROOT/'frozen_history_production_installation.json',dict(installed=True,utc=time.time(),bindings=bindings,
  installed_sources={p:sha256(PROJECT/p) for p in list(bindings['staged'])+['tools/ab_reinitialized_local.py','tools/tight_project.py']},
  registered_opt_in_only=True,deployment_policy_unchanged=True,formal_training_started=False,new_physics=0))
 print('Frozen-core training reuse installed after actual GPU parity; no formal learning launched.')
if __name__=='__main__':main()
