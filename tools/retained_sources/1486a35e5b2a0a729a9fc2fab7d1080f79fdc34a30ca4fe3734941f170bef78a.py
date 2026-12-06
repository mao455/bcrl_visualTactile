"""Register fixed round3 deterministic full A/B development after actual PPO closes."""
import argparse,copy,json,subprocess,time
from pathlib import Path
import torch
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.state_benchmark import dagger_policy_identity
from visuotactile.inference_planning import backend_planning_profile
from visuotactile.training_resources import atomic_json

def prepare(role):
 completed=[p for p in ROOT.glob(f'residual_online01_{role}_attempt*') if (p/'project_complete.json').exists()]
 assert len(completed)==1;learning=completed[0];audit=read(learning/'learning_audit.json');assert audit['complete']
 assert read(learning/'project_exit.json')['children_reaped'] and read(learning/'project_complete.json')['stages']==2
 checkpoint=learning/'policy_round_03.pt';assert sha256(checkpoint)==audit['checkpoint_sha256']
 saved=torch.load(checkpoint,map_location='cpu',weights_only=False);reg=read(learning/'plan.json');pair=dagger_policy_identity(saved,str(checkpoint));k=reg['K']
 assert saved['online_learning']['round']==3 and saved['online_learning']['actor_optimizer_updates']==audit['actor_updates']
 assert saved['online_learning']['deterministic_deployment'] and not saved['online_learning']['critic_at_inference'] and not saved['online_learning']['expert_at_inference']
 assert pair['frontend_sha256']==reg['pair']['frontend_sha256']
 original=torch.load(reg['pair']['backend'],map_location='cpu',weights_only=False)
 assert saved['configuration']['sensor_geometry']==original['configuration']['sensor_geometry']
 assert saved['configuration']['local_feedback_adapter']==original['configuration']['local_feedback_adapter']
 out=ROOT/f'residual_online01_eval_{role}_attempt01';out.mkdir(exist_ok=False)
 template=ROOT/f'r02_eval_{role}_e60_attempt01';plan=copy.deepcopy(read(template/'plan.json'))
 assert [c['spec']['seed'] for c in plan['cases']]==read(ROOT/'registration.json')['seeds']['development']
 plan['cases']+=copy.deepcopy(read(ROOT/f'fresh_local_development_20261204_01/{role}_local_attempt01/plan.json')['cases'])
 assert len(plan['cases'])==16 and len({c['spec']['seed'] for c in plan['cases']})==16
 for case in plan['cases']:case['opportunity']='autonomous_deterministic_local_ppo_mean'
 plan.pop('technical_retry',None);plan.pop('sensor_geometry_reuse',None)
 plan.update(pairs={role:pair},inference_planning={role:backend_planning_profile(saved,k)},resource_root=str(out),utc=time.time(),
  source_sha256={str(p):sha256(p) for folder in ['tools','visuotactile'] for p in sorted((PROJECT/folder).rglob('*.py'))},source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
  selection='Fixed online round3; original complete frontend/rear frozen, existing local197MLP adapted with actual native reward on registered training families. Deterministic mean, no critic/no sampling/no expert. Opened old8/fresh8 development only.',
  learning_registration_sha256=sha256(learning/'plan.json'),learning_audit_sha256=sha256(learning/'learning_audit.json'))
 session=read(ROOT/'session.json');session.update(resource_root=str(out),owned_worker_roots=[str(out)],planning_hz=60/k)
 atomic_json(out/'session.json',session);atomic_json(out/'plan.json',plan)
 job=PROJECT/'configs/experiments/ab_next_stage_20261203'/f'{out.name}.json'
 atomic_json(job,dict(version='tight_project_job_v1',operation='evaluate',resource_root=str(out),stages=[dict(entry='evaluate',args=['--output',str(out)])]))
 print(json.dumps(dict(role=role,job=str(job),pair=pair)))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('role',choices=['A','B']);prepare(p.parse_args().role)
