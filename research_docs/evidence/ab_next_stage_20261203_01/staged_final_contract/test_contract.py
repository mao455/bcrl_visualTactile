"""Synthetic metadata-only checks; never open a reserved physical initial state."""
import copy,importlib.util,json,tempfile,time
from pathlib import Path
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
stage=Path(__file__).parent
spec=importlib.util.spec_from_file_location('final_contract',stage/'ab_final_evaluation.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
checks=[]
with tempfile.TemporaryDirectory(prefix='ab_final_contract_') as temporary:
 root=Path(temporary);out=root/'wave';out.mkdir();weights=root/'fake_weights';weights.write_bytes(b'synthetic-checkpoint')
 source=root/'synthetic.py';source.write_text('x=1\n');reservation=root/'reservation.json'
 seeds=list(range(1000,1032));atomic_json(reservation,dict(seeds=dict(final_reserve=seeds)))
 pair=dict(frontend=str(weights),backend=str(weights),frontend_sha256=sha256(weights),backend_sha256=sha256(weights))
 policy=dict(role='A',pair=pair,K=6,inference_planning=dict(H=24,K=6))
 cases=[dict(name=f'A_final_{seed}',role='A',video=False,opportunity='independent_final_autonomous',
  spec=dict(seed=seed,split='final_test',family=f'ab_next_final_{seed}',layout=dict(distance_m=.1))) for seed in seeds[:8]]
 session=dict(deadline=time.time()+120);atomic_json(out/'session.json',session)
 plan=dict(final_freeze_path=str(root/'freeze.json'),final_policy_key='A_candidate',pairs={'A':pair},
  source_sha256={str(source):sha256(source)},kind='autonomous',test_used=True,holdout_contract='layout_final_test_v1',
  expert_permission=False,paired_queue=True,planning_stride=6,inference_planning={'A':policy['inference_planning']},
  cases=cases,batch=dict(lanes=2,version='whole_wave_complete_student_v1'))
 freeze=dict(version=module.VERSION,models_and_selection_frozen=True,frozen_utc=time.time()-1,deadline=time.time()+120,
  original_registration=str(reservation),original_registration_sha256=sha256(reservation),seeds=seeds,
  policies={key:copy.deepcopy(policy) for key in ['A_original','A_candidate','B_original','B_candidate']},
  total_unique_opportunities=128,source_sha256=plan['source_sha256'],plans={})
 for key in freeze['policies']:freeze['policies'][key]['role']=key[0]
 def write(p,f):
  atomic_json(out/'plan.json',p);f=copy.deepcopy(f)
  f['plans'][str(out)]=dict(sha256=sha256(out/'plan.json'),session_sha256=sha256(out/'session.json'),cases=copy.deepcopy(p['cases']),attempt=1)
  atomic_json(root/'freeze.json',f);atomic_json(root/'freeze.binding.json',dict(sha256=sha256(root/'freeze.json')))
 write(plan,freeze);module.validate(out);checks.append('registered synthetic wave accepted')
 mutations=[('expert enabled',lambda p,f:p.update(expert_permission=True)),
  ('wrong stride',lambda p,f:p.update(planning_stride=3)),
  ('heldout flag absent',lambda p,f:p.update(test_used=False)),
  ('duplicate opportunity',lambda p,f:p['cases'].__setitem__(1,copy.deepcopy(p['cases'][0]))),
  ('unreserved initial',lambda p,f:p['cases'][0]['spec'].update(seed=9999)),
  ('training split in final',lambda p,f:p['cases'][0]['spec'].update(split='train')),
  ('relaxed layout',lambda p,f:p['cases'][0]['spec']['layout'].update(distance_m=.05)),
  ('missing original comparison',lambda p,f:f['policies'].pop('A_original')),
  ('incomplete opportunity total',lambda p,f:f.update(total_unique_opportunities=96)),
  ('four lanes',lambda p,f:p['batch'].update(lanes=4)),
  ('no model freeze',lambda p,f:f.update(models_and_selection_frozen=False))]
 for name,mutate in mutations:
  p=copy.deepcopy(plan);f=copy.deepcopy(freeze);mutate(p,f);write(p,f)
  try:module.validate(out)
  except (ValueError,KeyError):checks.append(name+' rejected')
  else:raise AssertionError(name)
 write(plan,freeze);source.write_text('x=2\n')
 try:module.validate(out)
 except ValueError:checks.append('changed frozen source rejected')
 else:raise AssertionError('source drift')
 source.write_text('x=1\n');weights.write_bytes(b'mutated-checkpoint')
 try:module.validate(out)
 except ValueError:checks.append('changed frozen weights rejected')
 else:raise AssertionError('weight drift')
atomic_json(stage/'contract_checks.json',dict(passed=True,checks=checks,synthetic_only=True,physics_episodes=0,reserved_final_states_opened=False))
print(json.dumps(checks))
