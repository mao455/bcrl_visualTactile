"""Install the reviewed optional estimator variant only after current owners close."""
import json,time,shutil
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
stage=ROOT/'staging/reinit_shared'
assert read(stage/'gate.json')['passed']
for role in 'AB':
    learning=ROOT/f'correction_r02_{role}_e60_attempt01'
    assert read(learning/'project_complete.json')['stages']==6
    assert read(learning/'project_exit.json')['children_reaped']
    attempts=list(ROOT.glob(f'r02_eval_{role}_e60_attempt*'))
    assert attempts
    completed=0
    for root in attempts:
        assert read(root/'project_exit.json')['children_reaped']
        if (root/'project_complete.json').exists():completed+=1
    assert completed==1
assert time.time()<read(ROOT/'session.json')['deadline']-3600
bindings=read(stage/'bindings.json')
for name,digest in bindings['original_sources'].items():
    assert sha256(PROJECT/name)==digest,('Production changed since staging',name)
for name,digest in bindings['staged_sources'].items():
    assert sha256(stage/name)==digest
    compile((stage/name).read_text(),name,'exec')
path=PROJECT/'tools/tight_project.py';text=path.read_text()
needle='    "ab_sensor_reuse_gate": ("prepare", "tools.ab_sensor_reuse_gate", []),'
assert text.count(needle)==1 and '"ab_sensor_reinit_gate"' not in text
new=text.replace(needle,needle+'\n    "ab_sensor_reinit_gate": ("prepare", "tools.ab_sensor_reinit_gate", []),')
compile(new,str(path),'exec')
for name in bindings['staged_sources']:shutil.copy2(stage/name,PROJECT/name)
shutil.copy2(ROOT/'staging/ab_sensor_reinit_gate.py',PROJECT/'tools/ab_sensor_reinit_gate.py')
path.write_text(new)
atomic_json(ROOT/'reinit_shared_installation.json',dict(utc=time.time(),bindings=bindings,
    production_sources={n:sha256(PROJECT/n) for n in list(bindings['staged_sources'])+['tools/ab_sensor_reinit_gate.py','tools/tight_project.py']},
    prior_owners_reaped=True,default_behavior_unchanged=True,gpu_gate_pending=True,physics_dispatched=False))
print('Optional shared-estimator reinitialization installed; GPU gate still required.')
