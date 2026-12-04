import json,shutil,subprocess,time
from pathlib import Path
from tools.ab_next_stage import ROOT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
r=ROOT/'sensor_teacher_round01_attempt01/learning_data_attempt01';assert read(r/'project_exit.json')['children_reaped'] and read(r/'project_complete.json')['stages']==3
assert subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).decode().strip()==''
patch=ROOT/'staging/sensor_teacher01_learning/source_patch';rows=read(patch/'manifest.json')
for row in rows:
 p=Path(row['target']);assert (not p.exists()) if row['original_sha256'] is None else sha256(p)==row['original_sha256'];assert sha256(row['staged'])==row['staged_sha256']
for row in rows:shutil.copyfile(row['staged'],row['target'])
wrapper='''"""Extend the matched nominal cache using a registered verified worker."""\nimport argparse,runpy,sys\nfrom pathlib import Path\nfrom tools.ab_next_stage import read\nfrom visuotactile.compact import sha256\nif __name__=='__main__':\n p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--role',choices=['A','B'],required=True);a=p.parse_args();reg=read(a.root/'registration.json');script=Path(reg['nominal_script']);assert sha256(script)==reg['nominal_script_sha256'];sys.argv=[str(script),'--root',str(a.root),'--role',a.role];runpy.run_path(str(script),run_name='__main__')\n'''
Path('tools/ab_sensor_teacher_nominal.py').write_text(wrapper)
p=Path('tools/tight_project.py');s=p.read_text();needle='    "ab_sensor_teacher_data":';assert needle in s and '"ab_sensor_teacher_nominal"' not in s;s=s.replace(needle,'    "ab_sensor_teacher_nominal": ("train", "tools.ab_sensor_teacher_nominal", []),\n'+needle);p.write_text(s)
shutil.copyfile(ROOT/'staging/sensor_teacher01_learning/test_sensor_teacher_contract.py','tests/test_sensor_teacher_contract.py')
atomic_json(ROOT/'sensor_teacher01_source_installation.json',dict(installed=True,utc=time.time(),no_active_scientific_owners=True,patches=rows,wrapper_sha256=sha256('tools/ab_sensor_teacher_nominal.py'),entry_sha256=sha256(p)))
print(json.dumps(dict(installed=True,utc=time.time())))
