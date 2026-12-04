"""Prepare a bounded actual sensor-teacher takeover pilot after closed autonomy."""
import ast,copy,json,subprocess,time
from pathlib import Path
import torch
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.training_expansion import make_registry,registry_binding,read_registry
from visuotactile.state_benchmark import dagger_policy_identity,dagger_configuration
from visuotactile.position_control import ExpertPositionBridge
from visuotactile.inference_planning import backend_planning_profile
from visuotactile.adaptive_takeover import profile

def prepare():
 decision_path=ROOT/'sensor_takeover01_decision.json';decision=read(decision_path);assert decision['proceed']
 audit_path=ROOT/'sensor_teacher01_local_audit_v1/summary.json';audit=read(audit_path)
 assert audit['complete'] and audit['all_attempts_reaped'] and sha256(audit_path)==decision['closed_autonomy_sha256']
 for p in Path('/proc').iterdir():
  if not p.name.isdigit():continue
  try:args=(p/'cmdline').read_bytes().split(b'\0')
  except (OSError,ProcessLookupError):continue
  assert not (b'tools.tight_project' in args and any(b'ab_next_stage_20261203' in x for x in args)),p
 session=read(ROOT/'session.json');assert session['deadline']-time.time()>4*3600
 from scripts.tight_layout_20261116.pilot import displacement
 session['layout']=dict(version='peg_spacing_reset_v1',distance_m=.1,translation_xy_m=displacement(session['domain'],.1).tolist(),hole_unchanged=True)
 sources={r:ROOT/'sensor_teacher_round01_attempt01/learning_data_attempt01'/r/'state_data/data.json' for r in 'AB'}
 prior=read(ROOT/'sensor_teacher_round01_attempt01/training_expansion_registry.json')
 assert sorted(r['seed'] for r in prior['families'].values())==list(range(291204140,291204148))
 old=PROJECT/'outputs/diagnostics/tight_paired_dagger_20261122_01'
 registry=make_registry('ab20261204_sensor_takeover01',session['domain'],[],sources,old/'all_historical_partitions.json',old/'all_frozen_families.json',created_utc=time.time(),revisit_families=list(prior['families']),reset_layout=session['layout'])
 parent=ROOT/'sensor_takeover01_attempt01';parent.mkdir(exist_ok=False)
 atomic_json(parent/'training_expansion_registry.json',registry);binding=registry_binding(parent/'training_expansion_registry.json');read_registry(binding,read(sources['A']))
 stage=ROOT/'staging';worker=stage/'sensor_teacher_takeover_candidate_v2.py'
 def actor_ast(path):return ast.dump(next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='SensorActorStream'))
 assert actor_ast(worker)==actor_ast(stage/'sensor_teacher_collection_candidate_v3.py')
 atomic_json(parent/'inherited_actor_gate.json',dict(passed=True,worker_sha256=sha256(worker),sensor_actor_stream_ast_exact=True,validated_full_capture_worker_sha256=sha256(stage/'sensor_teacher_collection_candidate_v3.py'),scope='Exact unchanged real sensor actor implementation already exercised on eight actual full demonstrations; new student/takeover integration still requires actual capture audit'))
 # Install only the dispatcher; scientific worker is separately SHA-frozen.
 wrapper=PROJECT/'tools/ab_sensor_teacher_takeover.py';assert not wrapper.exists()
 code=(PROJECT/'tools/ab_sensor_teacher_capture.py').read_text().replace('expert capture worker','expert takeover worker')
 compile(code,str(wrapper),'exec')
 entry=PROJECT/'tools/tight_project.py';before=entry.read_text();assert 'ab_sensor_teacher_takeover' not in before
 (parent/'tight_project_before_install.py').write_text(before)
 modified=before.replace('ENTRIES = {\n','ENTRIES = {\n    "ab_sensor_teacher_takeover": ("dagger", "tools.ab_sensor_teacher_takeover", []),\n');assert modified!=before
 wrapper.write_text(code);entry.write_text(modified)
 source={str(p):sha256(p) for folder in ['tools','visuotactile'] for p in sorted((PROJECT/folder).rglob('*.py'))};source[str(worker)]=sha256(worker)
 pairs={};planning={};training=read(ROOT/'sensor_teacher01_local_training_complete.json')
 for role,k in [('A',6),('B',3)]:
  selected=next(r for r in training['rows'] if r['role']==role);checkpoint=Path(selected['backend']);assert sha256(checkpoint)==selected['backend_sha256']
  payload=torch.load(checkpoint,map_location='cpu',weights_only=False);pairs[role]=dagger_policy_identity(payload,str(checkpoint));planning[role]=backend_planning_profile(payload,k)
 cases=[]
 from visuotactile.narrow_data import direct_configuration
 for row in registry['families'].values():
  plain=direct_configuration(session['domain'],row['seed']);reset=row['narrow_reset']
  for role in 'AB':
   name=f'sensor_takeover01_{role}_{row["seed"]}'
   spec=dict(identity=name,family=row['family'],split='train',cohort='dagger_train',source_identity=row['source_identity'],seed=row['seed'],event_seed=row['seed']+200000,narrow_reset=reset,collision_gate='live_collision_mesh_bounds_v1',takeover_tick=10**9,training_expansion=binding,initial_configuration_sha256=row['configuration_sha256'],layout=session['layout'],video=False,reset_admission=dict(unshifted_object_xy_m=plain['fixed_start_pose'][:2],object_xy_m=reset['fixed_start_pose'][:2],hole_xy_m=[reset['hole_x_range'][0],reset['hole_y_range'][0]],displacement_xy_m=session['layout']['translation_xy_m'],tolerance_m=1e-5))
   bridge=dict(version=ExpertPositionBridge.version,expert_speed=ExpertPositionBridge.speed_scheme,trigger=profile('alignment',never_entered_only=True))
   dagger_configuration(bridge,spec,read(sources[role]));cases.append(dict(role=role,name=name,spec=spec,dagger=bridge))
 registration=dict(utc=time.time(),families=sorted(r['seed'] for r in registry['families'].values()),cases=cases,pairs=pairs,opportunities=16,training_only=True,final_test_opened=False,decision_sha256=sha256(decision_path),registry=binding,retry_policy=dict(max_preaction_attempts=3,constructor_timeout_s=300,physical_failures_never_retried=True,illegal_never_replaced=True),scope='Previously registered eight train families revisited by both complete118-pool students; actual sensor teacher prefix plus executed takeover suffix only, one lane per owner; neither autonomous benchmark nor hidden-state counterfactual',training_not_automatic=True)
 atomic_json(parent/'registration.json',registration);jobs=[]
 for role,k in [('A',6),('B',3)]:
  out=parent/f'collect_{role}_attempt01';out.mkdir()
  s=copy.deepcopy(session);s.update(resource_root=str(out),owned_worker_roots=[str(out)],planning_hz=60/k);atomic_json(out/'session.json',s)
  own=[x for x in cases if x['role']==role]
  plan=dict(kind='sensor_conditioned_executed_teacher_takeover_v1',role=role,K=k,inference_planning=planning[role],pair=pairs[role],specs=[x['spec'] for x in own],takeovers={x['name']:x['dagger'] for x in own},source_data=str(sources[role]),source_data_sha256=sha256(sources[role]),registered_train_families=list(registry['families']),training_expansion_registry=binding,source_sha256=source,worker_script=str(worker),worker_script_sha256=sha256(worker),expert_sha256=session['expert_sha256'],final_test_opened=False,utc=time.time(),collection_registration=dict(path=str(parent/'registration.json'),sha256=sha256(parent/'registration.json')),physical_retry=False)
  atomic_json(out/'plan.json',plan)
  job=PROJECT/'configs/experiments/ab_next_stage_20261203'/f'sensor_takeover01_{role}_attempt01.json';atomic_json(job,dict(version='tight_project_job_v1',operation='dagger',resource_root=str(out),stages=[dict(entry='ab_sensor_teacher_takeover',args=['--output',str(out)])]))
  jobs.append(dict(role=role,root=str(out),job=str(job)))
 atomic_json(parent/'jobs.json',jobs);print(json.dumps(jobs))
if __name__=='__main__':prepare()
