"""Register unchanged opened development families after one complete learning role closes."""
import argparse,copy,json,subprocess,time
import torch
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.state_benchmark import dagger_policy_identity
from visuotactile.inference_planning import backend_planning_profile
from visuotactile.sensor_reuse import VERSION
from visuotactile.training_resources import atomic_json

def prepare(role):
 k=6 if role=='A' else 3;h=24 if role=='A' else 12
 learning=ROOT/f'correction_r02_{role}_e60_attempt01'
 assert read(learning/'project_exit.json')['children_reaped'] and read(learning/'project_complete.json')['stages']==6
 front=learning/role/'training/milestone_epoch_60.pt';checkpoint=learning/role/'backend'/role/'training/comparison_epoch_60.pt'
 done=read(learning/role/'training/finished.json');assert done['complete'] and done['epochs']==60 and done['updates']==2640
 saved=torch.load(checkpoint,map_location='cpu',weights_only=False);assert saved['contract']['horizon']==h and saved['updates']>0
 pair=dagger_policy_identity(saved,str(checkpoint));assert pair['frontend_sha256']==sha256(front)
 frontend=torch.load(front,map_location='cpu',weights_only=False)
 assert frontend['configuration']['frontend_sensor_geometry']['sensor']==saved['configuration']['sensor_geometry']
 index=read(learning/role/'backend'/role/'nominal/index.json')
 assert index['base_sha256']==sha256(front) and index['planning_cadence']['planning_stride']==k
 out=ROOT/f'r02_eval_{role}_e60_attempt01';out.mkdir(exist_ok=False)
 template=ROOT/f'dual_geometry_eval_{role}_e60_attempt{2 if role=="A" else 1:02d}'
 plan=copy.deepcopy(read(template/'plan.json'))
 for case in plan['cases']:case['opportunity']='autonomous_r02_fixed_front60_rear60_current_geometry_reuse'
 assert [c['spec']['seed'] for c in plan['cases']]==read(ROOT/'registration.json')['seeds']['development']
 plan.pop('technical_retry',None)
 plan.update(pairs={role:pair},inference_planning={role:backend_planning_profile(saved,k)},resource_root=str(out),
  sensor_geometry_reuse={role:dict(version=VERSION,frontend_sha256=pair['frontend_sha256'])},
  source_sha256={str(p):sha256(p) for folder in ['tools','visuotactile'] for p in sorted((PROJECT/folder).rglob('*.py'))},
  source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),utc=time.time(),
  selection='Fixed new correction60 complete pair; opened8 development only; expert disabled from first observation',
  learning_registration_sha256=sha256(learning/'registration.json'))
 session=read(ROOT/'session.json');session.update(resource_root=str(out),owned_worker_roots=[str(out)],planning_hz=60/k)
 atomic_json(out/'session.json',session);atomic_json(out/'plan.json',plan)
 job=PROJECT/'configs/experiments/ab_next_stage_20261203'/f'{out.name}.json'
 atomic_json(job,dict(version='tight_project_job_v1',operation='evaluate',resource_root=str(out),stages=[dict(entry='evaluate',args=['--output',str(out)])]))
 print(json.dumps(dict(role=role,job=str(job),pair=pair)))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('role',choices=['A','B']);prepare(p.parse_args().role)
