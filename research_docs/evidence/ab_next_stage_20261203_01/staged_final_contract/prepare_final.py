"""Prepare all frozen final opportunities only after explicit candidate selection.

Staging this module opens no initial states. Execution requires the production
contract entry, a concrete selected pair per role, and no scientific owner.
"""
import argparse,copy,json,subprocess,time
from pathlib import Path
import torch
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.training_expansion import configuration_for_layout
from visuotactile.narrow_data import direct_configuration
from visuotactile.state_benchmark import dagger_policy_identity
from visuotactile.inference_planning import backend_planning_profile

def prepare(selection_path):
 from tools.ab_final_evaluation import validate,VERSION
 from tools.tight_project import ENTRIES
 assert ENTRIES['ab_final_evaluate']==('evaluate','tools.ab_final_evaluation',[])
 selection_path=selection_path.resolve();selection=read(selection_path)
 assert selection['models_and_selection_frozen'] and set(selection['candidates'])=={'A','B'}
 assert selection['selection_uses_final_outcomes'] is False
 for p in Path('/proc').iterdir():
  if not p.name.isdigit():continue
  try:argv=[x.decode() for x in (p/'cmdline').read_bytes().split(b'\0') if x]
  except (FileNotFoundError,ProcessLookupError,PermissionError):continue
  if '-m' in argv and argv[argv.index('-m')+1:argv.index('-m')+2]==['tools.tight_project'] and 'ab_next_stage_20261203' in ' '.join(argv):raise RuntimeError('Close scientific owner before final freeze: '+p.name)
 session=read(ROOT/'session.json');registration=read(ROOT/'registration.json')
 assert time.time()<session['deadline']-2*3600,'Reserve a complete final run before opening any state'
 root=ROOT/'final32_frozen_01';root.mkdir(exist_ok=False);freeze_path=root/'freeze.json'
 source={str(p):sha256(p) for folder in ['tools','visuotactile'] for p in sorted((PROJECT/folder).rglob('*.py'))}
 policies={};templates={};seeds=registration['seeds']['final_reserve'];assert len(seeds)==32
 original=read(ROOT/'cadence_k12_first4_attempt01/plan.json')
 for role in 'AB':
  for variant in ['original','candidate']:
   key=role+'_'+variant
   if variant=='original':checkpoint=original['pairs'][role]['backend'];k=12;template=copy.deepcopy(original)
   else:
    selected=selection['candidates'][role];checkpoint=selected['backend'];k=selected['K']
    assert sha256(checkpoint)==selected['backend_sha256'];template=read(selected['template_plan'])
   saved=torch.load(checkpoint,map_location='cpu',weights_only=False);pair=dagger_policy_identity(saved,checkpoint)
   assert sha256(pair['frontend'])==pair['frontend_sha256'] and sha256(pair['backend'])==pair['backend_sha256']
   if variant=='candidate':assert template['pairs']=={role:pair}
   policies[key]=dict(role=role,variant=variant,pair=pair,H=saved['contract']['horizon'],K=k,inference_planning=backend_planning_profile(saved,k))
   templates[key]=template
 plans={};jobs=[]
 for wave in range(4):
  subset=seeds[wave*8:wave*8+8]
  for key in ['A_original','A_candidate','B_original','B_candidate']:
   policy=policies[key];role=policy['role'];template=templates[key]
   layout=copy.deepcopy(template['cases'][0]['spec']['layout']);assert layout['distance_m']==.1
   cases=[]
   for seed in subset:
    reset=configuration_for_layout(session['domain'],seed,layout);plain=direct_configuration(session['domain'],seed)
    spec=dict(identity=f'final_{seed}',family=f'ab_next_final_{seed}',split='final_test',cohort='independent_final',seed=seed,event_seed=seed+100000,
      collision_gate='live_collision_mesh_bounds_v1',narrow_reset=reset,layout=layout,
      reset_admission=dict(unshifted_object_xy_m=plain['fixed_start_pose'][:2],object_xy_m=reset['fixed_start_pose'][:2],hole_xy_m=[reset['hole_x_range'][0],reset['hole_y_range'][0]],displacement_xy_m=layout['translation_xy_m'],tolerance_m=1e-5))
    cases.append(dict(name=f'{role}_final_{seed}',role=role,spec=spec,video=False,opportunity='independent_final_autonomous'))
   prior=None
   for attempt in [1,2,3]:
    out=root/f'{key}_wave{wave:02d}_attempt{attempt:02d}';out.mkdir()
    current=copy.deepcopy(session);current.update(resource_root=str(out),owned_worker_roots=[str(out)],planning_hz=60/policy['K']);atomic_json(out/'session.json',current)
    plan=copy.deepcopy(template)
    for name in ['technical_retry','learning_registration_sha256','fresh_variant','registration','registration_sha256','selection','source_data_sha256','source_session_sha256']:
     plan.pop(name,None)
    plan.update(kind='autonomous',test_used=True,holdout_contract='layout_final_test_v1',expert_permission=False,diagnostic_expert=None,paired_queue=True,
      cases=cases,pairs={role:policy['pair']},inference_planning={role:policy['inference_planning']},planning_stride=policy['K'],
      resource_root=str(out),source_sha256=source,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),utc=time.time(),
      final_freeze_path=str(freeze_path),final_policy_key=key,selection='Complete frozen independent final; preserve all opportunities and startup attempts; no post-final learning or selection')
    plan['batch'].update(seed=subset[0],lanes=2,vision_microbatch=2,verification_workers=0)
    if attempt>1:plan['technical_retry']=dict(attempt=attempt,max_attempts=3,prior_attempt=str(prior),student_actions_before=0,only_after_registered_startup_failure=True)
    atomic_json(out/'plan.json',plan)
    job=PROJECT/'configs/experiments/ab_next_stage_20261203'/f'final32_{out.name}.json'
    atomic_json(job,dict(version='tight_project_job_v1',operation='evaluate',resource_root=str(out),stages=[dict(entry='ab_final_evaluate',args=['--output',str(out)])]))
    plans[str(out)]=dict(sha256=sha256(out/'plan.json'),session_sha256=sha256(out/'session.json'),cases=cases,attempt=attempt,previous_attempt=str(prior) if prior else None,job=str(job),job_sha256=sha256(job))
    if attempt==1:jobs.append(dict(key=key,wave=wave,root=str(out),job=str(job),attempt=attempt))
    prior=out
 freeze=dict(version=VERSION,frozen_utc=time.time(),deadline=session['deadline'],models_and_selection_frozen=True,
   original_registration=str(ROOT/'registration.json'),original_registration_sha256=sha256(ROOT/'registration.json'),seeds=seeds,policies=policies,
   total_unique_opportunities=128,source_sha256=source,plans=plans,selection_path=str(selection_path),selection_sha256=sha256(selection_path),
   strict_task='same100mm layout, native complete grasp/transport/align/insert success; original execution semantics',
   retries='At most3 attempts, only before initial admission and actual action; no physical-failure retry or family replacement',
   scientific_scope='Final heldout only after this global freeze, final results never drive further learning or model selection')
 atomic_json(freeze_path,freeze);atomic_json(root/'freeze.binding.json',dict(sha256=sha256(freeze_path)))
 atomic_json(root/'dispatch.json',dict(jobs=jobs,max_gpu_owners=2,stagger_environment_constructors=True,unique_opportunities=128))
 for j in jobs:validate(j['root'])
 atomic_json(root/'prepared.json',dict(utc=time.time(),initial_plans=len(jobs),all_attempt_plans=len(plans),physics_episodes_started=0,freeze_sha256=sha256(freeze_path)))
 print(json.dumps(dict(root=str(root),initial_plans=len(jobs),all_attempt_plans=len(plans),physics_episodes_started=0)))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--selection',type=Path,required=True);a=p.parse_args();prepare(a.selection)
