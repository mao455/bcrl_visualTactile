from pathlib import Path
import json,collections,time
from visuotactile.vitac_report import collect
from visuotactile.vitac_evaluation import sources
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
r=Path('outputs/visuotactile/run/vitacformer_readout_20261129_01').resolve()
assert (r/'final32/complete.json').exists()
freeze=json.loads((r/'final32/freeze.json').read_text())
assert freeze['source_sha256']==sources()
assert freeze['registration_sha256']==sha256(r/'evaluation_registration.json')
for role in ['first','last']:
 assert freeze['pairs'][role]['checkpoint_sha256']==sha256(r/role/'training/epoch60.pt')
for key in ['frontend','backend']:
 p=freeze['pairs']['B'];assert sha256(p[key])==p[key+'_sha256']
checks={}
for stage,roles in [('aggregation_development',['old','author']),('development',['first','last','B']),('final32',['first','last','B'])]:
 rows,summary=collect(r,stage,roles);attempts=collections.Counter();batches=[];layout=[];commands=[];prior=[]
 for p in sorted((r/stage).glob('family*/plan.json')):
  d=json.loads(p.read_text());assert not d['expert_permission']
  if stage=='final32':assert d['source_sha256']==freeze['source_sha256']
  for c in d['cases']:attempts[(c['spec']['family'],c['role'])]+=1
  batches.append(dict(path=str(p),lanes=len(d['cases'])))
 assert max(attempts.values(),default=0)<=3
 for row in rows:
  if not row['software_complete']:continue
  p=Path(row['result_path']);d=json.loads(p.read_text())
  assert not d.get('expert_permission',False) and not d.get('expert_shadow_computed',False)
  a=p.parent/'actual_layout_admission.json'
  if a.exists():
   v=json.loads(a.read_text());assert v['passed'];layout.extend(v['rows'])
  if not row['legal']:continue
  assert a.exists()
  assert d['simulation_step_hz']==60 and d['physics_hz']==120
  commands.append(dict(family=row['family'],role=row['role'],submitted_target_max_error=d['submitted_target_max_error'],execution_command_feedback_max_error=d.get('execution_command_feedback_max_error'),actuator_target_max_error=d['actuator_target_max_error'],plan_hz=d['plan_hz']))
  assert d['submitted_target_max_error']<1e-6 and d['actuator_target_max_error']==0
  if row['role']!='B':assert d['execution_command_feedback_max_error']==0
  if row['role']!='B':
   assert d['plan_hz']==10
   n=d['native_inference'];assert n['action_posterior'] is False and n['teacher_future'] is False and n['dino'] is False
   for name in ['deterministic_prior_start.json','deterministic_prior_end.json']:
    v=json.loads((p.parent/name).read_text());assert v['prior']=='z=0' and not v['action_posterior'] and v['extra_random_draws']==0
   prior.append(dict(family=row['family'],role=row['role'],passed=True))
  else:assert d['plan_hz']==5
 pairs=summary['initial_pairs'];observed=[x['initial_pairing'] for x in pairs if x['initial_pairing'] is not None]
 assert all(x['passed'] for x in observed)
 checks[stage]=dict(opportunity_attempts=[dict(family=k[0],role=k[1],attempts=v) for k,v in sorted(attempts.items())],batches=batches,observed_layouts=len(layout),all_observed_layouts_passed=True,maximum_layout_error_m=max([max(x['errors'].values()) for x in layout],default=None),paired_initial_observed=len(observed),paired_initial_passed=sum(x['passed'] for x in observed),maximum_paired_initial_error=max([x['maximum'] for x in observed],default=None),commands=commands,prior=prior,summary=summary)
atomic_json(r/'evaluation_audit.json',dict(passed=True,utc=time.time(),frozen_sources=len(freeze['source_sha256']),freeze_sha256=sha256(r/'final32/freeze.json'),stages=checks,scope='Every attempted role counts toward its own3-attempt limit. Actual reset, observable pairing, frozen identities, no expert, deterministic prior and physical command/target receipts checked; hidden simulator state equality not claimed'))
print(json.dumps({k:v['summary']['policies'] for k,v in checks.items()},ensure_ascii=False,indent=2))
