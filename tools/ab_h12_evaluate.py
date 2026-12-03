import argparse,copy,json,time,subprocess
from pathlib import Path
import torch
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.state_benchmark import dagger_policy_identity
from visuotactile.inference_planning import backend_planning_profile
from visuotactile.training_resources import atomic_json

def prepare(role):
 k=6 if role=='A' else 3
 learning=ROOT/f'h12_{role.lower()}_k{k:02d}_e08_attempt01'
 assert read(learning/'project_exit.json')['children_reaped']
 assert read(learning/'project_complete.json')['stages']==6
 out=ROOT/f'h12_eval_{role}_k{k:02d}_attempt01'
 if out.exists():raise FileExistsError('Preserve evaluation identity: '+str(out))
 checkpoint=learning/role/'backend'/role/'training/comparison_epoch_8.pt'
 saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
 assert saved['contract']['horizon']==12 and saved['updates']>0
 assert read(learning/role/'training/finished.json')['updates']==288
 pair=dagger_policy_identity(saved,str(checkpoint));profile=backend_planning_profile(saved,k)
 template=read(ROOT/f'matched_eval_{role}_k{k:02d}_attempt01/plan.json');plan=copy.deepcopy(template)
 for case in plan['cases']:case['opportunity']='autonomous_genuine_h12_front8_rear8'
 plan.update(pairs={role:pair},inference_planning={role:profile},resource_root=str(out),
  source_sha256={str(p):sha256(p) for folder in ['tools','visuotactile'] for p in sorted((PROJECT/folder).rglob('*.py'))},
  source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),utc=time.time(),
  selection='Preregistered fixed H12 frontend epoch8, rear epoch8; no validation selection or test access',
  learning_registration_sha256=sha256(learning/'registration.json'))
 session=read(ROOT/'session.json');session.update(resource_root=str(out),owned_worker_roots=[str(out)],planning_hz=60/k)
 out.mkdir();atomic_json(out/'session.json',session);atomic_json(out/'plan.json',plan)
 job=PROJECT/'configs/experiments/ab_next_stage_20261203'/f'{out.name}.json'
 atomic_json(job,dict(version='tight_project_job_v1',operation='evaluate',resource_root=str(out),stages=[dict(entry='evaluate',args=['--output',str(out)])]))
 print(json.dumps(dict(role=role,output=str(out),job=str(job),pair=pair)))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('role',choices=['A','B']);a=p.parse_args();prepare(a.role)
