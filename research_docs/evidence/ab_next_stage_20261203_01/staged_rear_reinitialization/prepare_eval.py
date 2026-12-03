"""Register frozen R04 local policies with the independently gated estimator variant."""
import copy,json,subprocess,time
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json

def main():
 gate=ROOT/'rear_reinitialize_gate_r04_attempt01';result=read(gate/'result.json')
 assert result['passed'] and read(gate/'project_exit.json')['children_reaped']
 assert read(ROOT/'local_feedback_r04_audit_v1/summary.json')['complete']
 from visuotactile.rear_sensor_runtime import VERSION
 rows=[];source={str(p):sha256(p) for folder in ['tools','visuotactile'] for p in sorted((PROJECT/folder).rglob('*.py'))}
 for role in 'AB':
  ref=next(p for p in ROOT.glob(f'local_feedback_r04_eval_{role}_e60_attempt*') if (p/'project_complete.json').exists());assert read(ref/'project_exit.json')['children_reaped']
  plan=copy.deepcopy(read(ref/'plan.json'));out=ROOT/f'rear_reinitialize_r04_eval_{role}_attempt01';out.mkdir(exist_ok=False);pair=plan['pairs'][role]
  assert pair['backend_sha256']==next(r for r in result['rows'] if r['role']==role)['backend_sha256']
  plan.pop('technical_retry',None)
  plan.update(resource_root=str(out),source_sha256=source,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),utc=time.time(),
   rear_sensor_reinitialization={role:dict(version=VERSION,frontend_sha256=pair['frontend_sha256'],extension=read(gate/'registration.json')['extension'],gate=str(gate/'result.json'),gate_sha256=sha256(gate/'result.json'))},
   selection='Same frozen R04 local policy and original normalization; optional current-sensor reacquisition only; old8/fresh8 opened development reported separately; no expert')
  assert len(plan['cases'])==16 and plan['test_used'] is False
  for case in plan['cases']:case['opportunity']='autonomous_rear_sensor_reinitialize_r04'
  session=read(ref/'session.json');session.update(resource_root=str(out),owned_worker_roots=[str(out)])
  atomic_json(out/'session.json',session);atomic_json(out/'plan.json',plan)
  job=PROJECT/'configs/experiments/ab_next_stage_20261203'/f'{out.name}.json';atomic_json(job,dict(version='tight_project_job_v1',operation='evaluate',resource_root=str(out),stages=[dict(entry='evaluate',args=['--output',str(out)])]))
  rows.append(dict(role=role,root=str(out),job=str(job),reference=str(ref),backend_sha256=pair['backend_sha256']))
 atomic_json(ROOT/'rear_reinitialize_r04_evaluation_registration.json',dict(utc=time.time(),jobs=rows,unique_opportunities=32,old8_fresh8_separate=True,maximum_gpu_owners=2,maximum_startup_attempts=3,startup_timeout_s=300,physical_failures_retried=False,final_test_opened=False))
 print(json.dumps(rows))
if __name__=='__main__':main()
