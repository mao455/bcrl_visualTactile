import json,time,subprocess,sys
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
sys.path.insert(0,str(ROOT/'staging'));import sensor_teacher_data_pipeline as p
assert subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).decode().strip()==''
assert read(ROOT/'reliable_local_r04_audit_v1/summary.json')['complete']
entries,receipts=p.closed_entries();p.DATA.mkdir(exist_ok=False)
session=read(ROOT/'session.json');session.update(resource_root=str(p.DATA),owned_worker_roots=[str(p.DATA)]);atomic_json(p.DATA/'session.json',session)
decision=dict(utc=time.time(),proceed=True,closed_development_audit=str(ROOT/'reliable_local_r04_audit_v1/summary.json'),closed_development_audit_sha256=sha256(ROOT/'reliable_local_r04_audit_v1/summary.json'),admission_receipts=receipts,accepted_actual_demonstrations=8,accepted_actual_ticks=2561,original110train_and6validation_retained=True,original_action_proprio_geometry_affines_retained=True,rationale='Complete autonomous quality-gate and target-replacement trials did not improve; actual sensor-conditioned frozen teacher completes all8 new registered training opportunities. Test additive actual-execution data coverage with same centerMLP and frozen complete parents, before further architecture changes.',learning='Center-distance MLP197-256-256-29 only, fixed60 complete passes, original A H24/K6 and B genuineH12/K3,DDIM16; no teacher overlay; original frontend/rear frozen; updates recomputed from new118 population, not equal-update claim',evaluation='Both opened old8/fresh8 cohorts, all32 opportunities retained; no collision replacement/physical retry',final_test_opened=False)
atomic_json(ROOT/'sensor_teacher01_learning_decision.json',decision)
script=ROOT/'staging/sensor_teacher_data_pipeline.py'
atomic_json(p.DATA/'registration.json',dict(utc=time.time(),admission_receipts=receipts,builder=str(p.BUILDER),builder_sha256=sha256(p.BUILDER),script=str(script),script_sha256=sha256(script),decision_sha256=sha256(ROOT/'sensor_teacher01_learning_decision.json')))
wrapper='''"""Execute the registered actual sensor-teacher data extension."""\nimport argparse,runpy,sys\nfrom pathlib import Path\nfrom tools.ab_next_stage import read\nfrom visuotactile.compact import sha256\nif __name__=='__main__':\n p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True);p.add_argument('mode',choices=['aggregate','geometry']);a=p.parse_args();r=read(a.registration);script=Path(r['script']);assert sha256(script)==r['script_sha256'];sys.argv=[str(script),a.mode];runpy.run_path(str(script),run_name='__main__')\n'''
Path('tools/ab_sensor_teacher_data.py').write_text(wrapper)
path=Path('tools/tight_project.py');text=path.read_text();needle='    "ab_sensor_teacher_capture":';assert text.count(needle)==1 and '"ab_sensor_teacher_data"' not in text;text=text.replace(needle,'    "ab_sensor_teacher_data": ("prepare", "tools.ab_sensor_teacher_data", []),\n'+needle);path.write_text(text)
job=PROJECT/'configs/experiments/ab_next_stage_20261203/sensor_teacher01_data_attempt01.json'
atomic_json(job,dict(version='tight_project_job_v1',operation='prepare',resource_root=str(p.DATA),stages=[dict(entry='ab_sensor_teacher_data',args=['--registration',str(p.DATA/'registration.json'),'aggregate']),dict(entry='visual_cache',args=['--root',str(p.DATA),'--output',str(p.DATA),'--payload-audit-memo']),dict(entry='ab_sensor_teacher_data',args=['--registration',str(p.DATA/'registration.json'),'geometry'])]))
atomic_json(p.DATA/'installation.json',dict(utc=time.time(),all_previous_owners_reaped=True,wrapper_sha256=sha256('tools/ab_sensor_teacher_data.py'),entry_sha256=sha256('tools/tight_project.py')))
print(json.dumps(dict(job=str(job),root=str(p.DATA))))
