"""Unselected finite local-PPO registration template; needs a later research decision."""
import copy,json,subprocess,time
from pathlib import Path
import torch
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.state_benchmark import dagger_policy_identity
from visuotactile.inference_planning import backend_planning_profile
from visuotactile.training_expansion import read_registry
from visuotactile.local_feedback_adapter import PROFILE,CENTER_PROFILE
from visuotactile.training_resources import atomic_json
import importlib.util
HERE=Path(__file__).parent

def prepare():
 decision=ROOT/'residual_online01_learning_decision.json';d=read(decision);assert d['proceed'] and d['rounds']==3
 assert read(ROOT/'frontend_adapt12501_local_audit_v1/summary.json')['complete']
 assert read(ROOT/'frontend_adapt12501_local_learning_transition01.json')['evaluation_exit_code']==0
 assert time.time()<read(ROOT/'session.json')['deadline']-4*3600
 spec=importlib.util.spec_from_file_location('online_core',HERE/'ppo_core_candidate.py');core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
 jobs=[]
 for role,k in [('A',6),('B',3)]:
  chosen=d['parents'][role];checkpoint=Path(chosen['backend']);assert sha256(checkpoint)==chosen['backend_sha256']
  saved=torch.load(checkpoint,map_location='cpu',weights_only=False);pair=dagger_policy_identity(saved,str(checkpoint))
  assert saved['configuration']['local_feedback_adapter'] in (PROFILE,CENTER_PROFILE)
  original=read(ROOT/f'sensor_takeover01_attempt01/collect_{role}_attempt01/plan.json')
  registry=read_registry(original['training_expansion_registry']);specs=copy.deepcopy(original['specs'])
  assert len(specs)==8 and {s['seed'] for s in specs}==set(range(291204140,291204148))
  forbidden=set(read(ROOT/'registration.json')['seeds']['development'])|set(range(291204000,291204008))|set(range(291204020,291204036))|set(range(291203200,291203232))
  assert not {s['seed'] for s in specs}&forbidden
  for s in specs:
   row=registry['families'][s['family']]
   assert s['split']=='train' and s['seed']==row['seed'] and s['initial_configuration_sha256']==row['configuration_sha256'] and s['narrow_reset']==row['narrow_reset']
  root=ROOT/f'residual_online01_{role}_attempt01';root.mkdir(exist_ok=False)
  session=read(ROOT/'session.json');session.update(resource_root=str(root),owned_worker_roots=[str(root)],planning_hz=60/k)
  atomic_json(root/'session.json',session)
  script_paths=[HERE/name for name in ['worker_candidate.py','gate_candidate.py','controller_candidate.py','ppo_core_candidate.py']]
  plan=dict(kind=core.PROFILE['version'],utc=time.time(),role=role,K=k,H=saved['contract']['horizon'],pair=pair,inference_planning=backend_planning_profile(saved,k),profile=core.PROFILE,
   optimizer=dict(name='Adam',betas=[.9,.999],eps=1e-8,weight_decay=0.),rounds=3,opportunities_per_round=8,max_opportunities=24,specs=specs,
   training_expansion_registry=original['training_expansion_registry'],registered_train_families=list(registry['families']),
   source_sha256={str(p):sha256(p) for folder in ['tools','visuotactile'] for p in sorted((PROJECT/folder).rglob('*.py'))},
   source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
   worker_script=str(HERE/'worker_candidate.py'),gate_script=str(HERE/'gate_candidate.py'),script_sha256={str(p):sha256(p) for p in script_paths},
   learning_decision=str(decision),learning_decision_sha256=sha256(decision),
   exploration_seed=291204310+(0 if role=='A' else 1),critic_seed=291204312,minibatch_seed=291204313,
   scope='Three explicitly stochastic full on-policy training rounds on eight registered training families; all legal outcomes enter PPO, including failures. No expert loading/inference or truth actor inputs. Native post-action reward is privileged training information only. No changed physics/executor/success or final/development leakage.',
   fixed_selection='policy_round_03.pt; all earlier candidates and failures retained, no return-based checkpoint selection',
   supervised_age='Original supervised updates retained as ancestry; new PPO actor and critic steps separately counted, never added to expert-label exposure.',
   startup=dict(max_attempts=3,constructor_timeout_seconds=300,only_before_actions=True),physical_retry=False,replacement=False,final_test_opened=False)
  atomic_json(root/'plan.json',plan)
  job=PROJECT/'configs/experiments/ab_next_stage_20261203'/f'{root.name}.json'
  atomic_json(job,dict(version='tight_project_job_v1',operation='train',resource_root=str(root),stages=[dict(entry='ab_online_local',args=['gate','--output',str(root)]),dict(entry='ab_online_local',args=['run','--output',str(root)])]))
  jobs.append(dict(role=role,root=str(root),job=str(job)))
 atomic_json(ROOT/'residual_online01_jobs_attempt01.json',jobs);print(json.dumps(jobs))
if __name__=='__main__':prepare()
