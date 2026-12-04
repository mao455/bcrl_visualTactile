"""Register fresh development families for the frozen local heads and their parents."""
import copy,json,subprocess,time
from pathlib import Path
import torch
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.training_expansion import configuration_for_layout
from visuotactile.narrow_data import direct_configuration
from visuotactile.state_benchmark import dagger_policy_identity
from visuotactile.inference_planning import backend_planning_profile

def prepare():
 selection=read(ROOT/'fresh_development16_selection.json');assert selection['frozen']
 reservation=read(ROOT/'fresh_development16_reservation.json')
 for path in selection['require_closed_roots']:assert read(Path(path)/'project_exit.json')['children_reaped']
 out=ROOT/'fresh_development16_20261204_01';assert not out.exists()
 seeds=reservation['seeds'];assert len(seeds)==16
 assert not set(seeds)&set(read(ROOT/'registration.json')['seeds']['final_reserve'])
 out.mkdir();jobs=[];models={};templates={}
 for role in 'AB':
  prior=[p for p in ROOT.glob(f'local_feedback_eval_{role}_e60_attempt*') if (p/'project_complete.json').exists()]
  assert len(prior)==1 and read(prior[0]/'project_exit.json')['children_reaped']
  templates[role]=read(prior[0]/'plan.json')
  row=selection['models'][role]
  for variant,checkpoint in [('parent',row['parent_backend']),('local',row['candidate_backend'])]:
   assert sha256(checkpoint)==row[variant+'_sha256']
   saved=torch.load(checkpoint,map_location='cpu',weights_only=False);pair=dagger_policy_identity(saved,checkpoint)
   models[f'{role}_{variant}']=dict(role=role,variant=variant,H=row['H'],K=row['K'],pair=pair,inference_planning=backend_planning_profile(saved,row['K']))
 registration=dict(version='ab_fresh_development16_v1',utc=time.time(),seeds=seeds,models=models,opportunities=64,
  scope='Sixteen reserved fresh development families; all four frozen complete pairs; not final evaluation. Existing8 development used repeatedly are reported separately.',
  rationale='Check selected learning candidates against frozen original complete parents on16new development families, distinct from both repeatedly opened8cohorts and sealed final32',
  exclusion_search=reservation['exclusion_search'],reservation_sha256=sha256(ROOT/'fresh_development16_reservation.json'),selection_sha256=sha256(ROOT/'fresh_development16_selection.json'),
  original_registration=str(ROOT/'registration.json'),original_registration_sha256=sha256(ROOT/'registration.json'),
  no_family_replacement=True,no_physical_failure_retry=True,maximum_startup_attempts=3,startup_timeout_s=300,
  selection='Compare full autonomous success, retained parent successes, earliest failure and measured latency on these development families; no heldout feedback',
  frozen_models=True,final_test_opened=False)
 atomic_json(out/'registration.json',registration)
 for key,model in models.items():
  role=model['role'];run=out/f'{key}_attempt01';run.mkdir()
  session=read(ROOT/'session.json');session.update(resource_root=str(run),owned_worker_roots=[str(run)],planning_hz=60/model['K'])
  atomic_json(run/'session.json',session)
  plan=copy.deepcopy(read(selection['models'][role]['candidate_template_plan']) if model['variant']=='local' else templates[role]);layout=plan['cases'][0]['spec']['layout'];cases=[]
  for seed in seeds:
   reset=configuration_for_layout(session['domain'],seed,layout);plain=direct_configuration(session['domain'],seed)
   spec=dict(identity=f'fresh_development_{seed}',family=f'ab_fresh_development_{seed}',split='development',seed=seed,event_seed=seed+100000,
    cohort='fresh',collision_gate='live_collision_mesh_bounds_v1',narrow_reset=reset,layout=layout,
    reset_admission=dict(unshifted_object_xy_m=plain['fixed_start_pose'][:2],object_xy_m=reset['fixed_start_pose'][:2],
     hole_xy_m=[reset['hole_x_range'][0],reset['hole_y_range'][0]],displacement_xy_m=layout['translation_xy_m'],tolerance_m=1e-5))
   cases.append(dict(name=f'{role}_development_{seed}',role=role,spec=spec,video=False,opportunity='fresh_local_vs_parent_autonomous'))
  plan.pop('technical_retry',None)
  plan.pop('learning_registration_sha256',None)
  plan.update(cases=cases,pairs={role:model['pair']},inference_planning={role:model['inference_planning']},resource_root=str(run),utc=time.time(),
   source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
   source_sha256={str(p):sha256(p) for folder in ['tools','visuotactile'] for p in sorted((PROJECT/folder).rglob('*.py'))},
   registration=str(out/'registration.json'),registration_sha256=sha256(out/'registration.json'),selection=registration['selection'],
   fresh_variant=model['variant'])
  plan['batch']['seed']=seeds[0];atomic_json(run/'plan.json',plan)
  job=PROJECT/'configs/experiments/ab_next_stage_20261203'/f'fresh_development16_{key}_attempt01.json'
  atomic_json(job,dict(version='tight_project_job_v1',operation='evaluate',resource_root=str(run),stages=[dict(entry='evaluate',args=['--output',str(run)])]))
  jobs.append(dict(key=key,root=str(run),job=str(job)))
 atomic_json(out/'dispatch.json',dict(jobs=jobs,max_gpu_owners=2,stagger_environment_constructors=True))
 print(json.dumps(jobs))
if __name__=='__main__':prepare()
