import ast,json,shutil,time
from pathlib import Path
from tools.ab_next_stage import ROOT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
stage=ROOT/'staging/frozen_sensor_cache'
assert read(stage/'cpu_gate.json')['passed'] and read(stage/'cpu_gate.json')['module_sha256']==sha256(stage/'offline_sensor_cache.py')
for p in (ROOT/'correction_round03_attempt01').glob('collect_*_attempt*'):
 assert read(p/'project_exit.json')['children_reaped'],p
for path,digest in read(stage/'source_bindings.json').items():assert sha256(path)==digest,path
replacements={str(p.relative_to(stage)):p for folder in ['tools','visuotactile'] for p in (stage/folder).rglob('*.py')}
replacements['visuotactile/offline_sensor_cache.py']=stage/'offline_sensor_cache.py'
replacements['tools/ab_correction_r03_learning.py']=ROOT/'staging/ab_correction_r03_learning.py'
replacements['tools/ab_frozen_rear.py']=ROOT/'staging/ab_frozen_rear.py'
for target,p in replacements.items():ast.parse(p.read_text(),filename=str(p))
project=Path('tools/tight_project.py');before=project.read_text()
assert 'ab_correction_r03_aggregate' not in before
project_text=before.replace('ENTRIES = {','ENTRIES = {\n    "ab_correction_r03_aggregate": ("prepare", "tools.ab_correction_r03_learning", []),\n    "ab_frozen_rear": ("train", "tools.ab_frozen_rear", []),',1)
backup=stage/'preinstall';backup.mkdir(exist_ok=False)
receipt={}
for target,p in replacements.items():
 dst=Path(target)
 if dst.exists():
  saved=backup/target;saved.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(dst,saved)
 shutil.copy2(p,dst);receipt[target]=sha256(dst)
(backup/'tools/tight_project.py').write_text(before);project.write_text(project_text);receipt[str(project)]=sha256(project)
atomic_json(stage/'installed.json',dict(utc=time.time(),files=receipt,collection_owners_reaped=True))
print(json.dumps(receipt))
