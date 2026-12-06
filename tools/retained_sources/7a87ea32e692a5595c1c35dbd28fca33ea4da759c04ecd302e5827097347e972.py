import subprocess
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01';paths=[]
for row in read(out/'manifest.json')['files']:
 p=out/row['path'];assert sha256(p)==row['sha256'];assert p.suffix not in ['.pt','.h5','.hdf5','.mp4','.npy'];paths.append(str(p.relative_to(PROJECT)))
paths.append(str((out/'manifest.json').relative_to(PROJECT)))
for start in range(0,len(paths),400):subprocess.run(['git','add','-f','--',*paths[start:start+400]],check=True)
subprocess.run(['git','add','--','AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md','research_docs/AB_NEXT_STAGE_20261203.md','tools/tight_project.py','tools/ab_sensor_teacher_takeover.py','tests/test_dagger_takeover.py','configs/experiments/ab_next_stage_20261203/sensor_takeover01_A_attempt01.json','configs/experiments/ab_next_stage_20261203/sensor_takeover01_B_attempt01.json'],check=True)
subprocess.run(['git','-c','core.whitespace=cr-at-eol','diff','--cached','--check'],check=True)
subprocess.run(['git','commit','-m','Start registered sensor-teacher takeovers after complete A/B development'],check=True)
subprocess.run(['git','push','origin','HEAD:feature/tight-state-foundation'],check=True)
print(subprocess.check_output(['git','ls-remote','origin','refs/heads/feature/tight-state-foundation'],text=True))
