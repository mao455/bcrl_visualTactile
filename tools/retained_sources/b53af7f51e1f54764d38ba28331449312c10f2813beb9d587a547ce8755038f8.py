"""Install/register only after an explicit closed-collection learning decision."""
import importlib.util,json,subprocess,time
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
stage=ROOT/'staging/sensor_takeover01';decision=read(ROOT/'sensor_takeover01_learning_decision.json');assert decision['proceed']
audit=read(ROOT/'sensor_takeover01_attempt01/summary.json');assert audit['complete'] and audit['all_attempts_reaped'] and audit['admitted_corrections']>0
assert decision['collection_audit_sha256']==sha256(ROOT/'sensor_takeover01_attempt01/summary.json')
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:args=(p/'cmdline').read_bytes().split(b'\0')
 except OSError:continue
 assert not (b'tools.tight_project' in args and any(b'ab_next_stage_20261203' in a for a in args)),p
script=stage/'data_pipeline_cached.py';spec=importlib.util.spec_from_file_location('sensor_takeover_pipeline',script);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
entries,receipts=module.closed_entries();module.DATA.mkdir(exist_ok=False)
session=read(ROOT/'session.json');session.update(resource_root=str(module.DATA),owned_worker_roots=[str(module.DATA)]);atomic_json(module.DATA/'session.json',session)
patches=read(stage/'source_patch/manifest.json')
for row in patches:
 p=Path(row['target']);assert (sha256(p) if p.exists() else None)==row['original_sha256'];assert sha256(row['staged'])==row['staged_sha256']
for row in patches:
 p=Path(row['target']);before=module.DATA/'source_before'/p.relative_to(PROJECT)
 if p.exists():before.parent.mkdir(parents=True,exist_ok=True);before.write_bytes(p.read_bytes())
 p.write_bytes(Path(row['staged']).read_bytes())
target=PROJECT/'tests/test_sensor_takeover_contract.py';assert not target.exists();target.write_bytes((stage/target.name).read_bytes())
atomic_json(ROOT/'sensor_takeover01_source_installation.json',dict(installed=True,utc=time.time(),patches=patches,no_active_project_owner=True,decision_sha256=sha256(ROOT/'sensor_takeover01_learning_decision.json')))
atomic_json(module.DATA/'registration.json',dict(utc=time.time(),admission_receipts=receipts,builder=str(module.BUILDER),builder_sha256=sha256(module.BUILDER),script=str(script),script_sha256=sha256(script),decision_sha256=sha256(ROOT/'sensor_takeover01_learning_decision.json')))
job=PROJECT/'configs/experiments/ab_next_stage_20261203/sensor_takeover01_data_attempt01.json'
atomic_json(job,dict(version='tight_project_job_v1',operation='prepare',resource_root=str(module.DATA),stages=[dict(entry='ab_sensor_teacher_data',args=['--registration',str(module.DATA/'registration.json'),'aggregate']),dict(entry='visual_cache',args=['--root',str(module.DATA),'--output',str(module.DATA),'--payload-audit-memo']),dict(entry='ab_sensor_teacher_data',args=['--registration',str(module.DATA/'registration.json'),'geometry'])]))
print(json.dumps(dict(job=str(job),root=str(module.DATA),new_corrections=len(entries))))
