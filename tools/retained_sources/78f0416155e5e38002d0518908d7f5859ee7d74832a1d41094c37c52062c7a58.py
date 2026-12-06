import json,subprocess
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01';manifest=read(out/'manifest.json');paths=[]
for row in manifest['files']:
 p=out/row['path'];assert p.is_file() and sha256(p)==row['sha256']
 assert p.suffix not in ('.pt','.h5','.hdf5','.mp4','.npy')
 paths.append(str(p.relative_to(PROJECT)))
paths.append(str((out/'manifest.json').relative_to(PROJECT)))
for start in range(0,len(paths),400):subprocess.run(['git','add','-f','--',*paths[start:start+400]],check=True)
subprocess.run(['git','add','--','AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md','research_docs/AB_NEXT_STAGE_20261203.md','tools/tight_fresh_backend.py','tools/tight_project.py','visuotactile/anchor_continue.py','visuotactile/fresh_contracts.py','visuotactile/sensor_teacher_data_contract.py','tools/ab_sensor_teacher_data.py','tools/ab_sensor_teacher_nominal.py','tests/test_sensor_teacher_contract.py','configs/experiments/ab_next_stage_20261203/sensor_teacher01_data_attempt01.json','configs/experiments/ab_next_stage_20261203/sensor_teacher01_local_A_e60_attempt01.json','configs/experiments/ab_next_stage_20261203/sensor_teacher01_local_B_e60_attempt01.json','configs/experiments/ab_next_stage_20261203/sensor_teacher01_local_eval_A_e60_attempt01.json','configs/experiments/ab_next_stage_20261203/sensor_teacher01_local_eval_B_e60_attempt01.json','configs/experiments/ab_next_stage_20261203/sensor_teacher01_local_eval_B_e60_attempt02.json'],check=True)
subprocess.run(['git','-c','core.whitespace=cr-at-eol','diff','--cached','--check'],check=True)
subprocess.run(['git','commit','-m','Close 118-source A/B autonomous development and preserve all outcomes'],check=True)
subprocess.run(['git','push','origin','HEAD:feature/tight-state-foundation'],check=True)
print(subprocess.check_output(['git','ls-remote','origin','refs/heads/feature/tight-state-foundation'],text=True))
