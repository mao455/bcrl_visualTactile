"""Enforce the new32-family frozen full-policy contract before any heldout reset.

A/B original and selected complete pairs are frozen together. Every initial and
possible startup-only retry plan is hashed before the first opportunity opens.
The adapter delegates to the existing paired autonomous evaluator unchanged.
"""
import argparse,json,sys,time
from pathlib import Path
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json

VERSION='ab_next_stage_final32_frozen_v1'
def read(path):return json.loads(Path(path).read_text())

def validate(output):
 output=Path(output).resolve();plan=read(output/'plan.json')
 freeze_path=Path(plan['final_freeze_path']).resolve();freeze=read(freeze_path)
 binding=read(freeze_path.with_suffix('.binding.json'))
 if sha256(freeze_path)!=binding['sha256']:
  raise ValueError('Global freeze bytes changed')
 if freeze.get('version')!=VERSION or freeze.get('models_and_selection_frozen') is not True:
  raise ValueError('Explicit completed final32 freeze required')
 if not freeze['frozen_utc']<time.time()<freeze['deadline']:
  raise ValueError('Freeze and finite evaluation window differ')
 registration=read(freeze['original_registration'])
 if sha256(freeze['original_registration'])!=freeze['original_registration_sha256']:
  raise ValueError('Original seed reservation changed')
 seeds=freeze['seeds']
 if seeds!=registration['seeds']['final_reserve'] or len(seeds)!=32 or len(set(seeds))!=32:
  raise ValueError('Exactly the original32 unopened family reservation required')
 if set(freeze['policies'])!={'A_original','A_candidate','B_original','B_candidate'}:
  raise ValueError('Both original and selected complete A/B policies required')
 if freeze.get('total_unique_opportunities')!=128:
  raise ValueError('All128 unique opportunities must be retained')
 if any(v['role']!=k[0] for k,v in freeze['policies'].items()):
  raise ValueError('Original/candidate A/B identities differ')
 key=plan['final_policy_key'];policy=freeze['policies'][key];role=policy['role']
 expected=freeze['plans'][str(output)]
 if sha256(output/'plan.json')!=expected['sha256'] or sha256(output/'session.json')!=expected['session_sha256']:
  raise ValueError('Frozen wave bytes changed')
 if plan['pairs']!={role:policy['pair']} or plan['source_sha256']!=freeze['source_sha256']:
  raise ValueError('Frozen policy or source population changed')
 if (plan.get('kind')!='autonomous' or plan.get('test_used') is not True or
     plan.get('holdout_contract')!='layout_final_test_v1' or plan.get('expert_permission') is not False or
     plan.get('diagnostic_expert') or plan.get('paired_queue') is not True):
  raise ValueError('Strict paired autonomous heldout path required')
 if plan.get('planning_stride')!=policy['K'] or plan['inference_planning']!={role:policy['inference_planning']}:
  raise ValueError('Frozen horizon/cadence profile changed')
 if plan['cases']!=expected['cases'] or len(plan['cases'])!=8:
  raise ValueError('Frozen ordered8-case wave differs')
 if plan['batch']['lanes']!=2 or plan['batch']['version']!='whole_wave_complete_student_v1':
  raise ValueError('Frozen2-lane complete evaluation path required')
 if len({c['spec']['seed'] for c in plan['cases']})!=8:
  raise ValueError('Duplicate opportunity in a wave')
 for case in plan['cases']:
  spec=case['spec']
  if (case['role']!=role or case.get('video') is not False or
      spec['seed'] not in seeds or spec['split']!='final_test' or
      spec['family']!=f"ab_next_final_{spec['seed']}" or
      spec['layout']['distance_m']!=.1 or case['opportunity']!='independent_final_autonomous'):
   raise ValueError('Final family/role/task scope differs')
 for path,digest in freeze['source_sha256'].items():
  if sha256(path)!=digest:raise ValueError('Frozen execution source changed: '+path)
 for p in freeze['policies'].values():
  for component in ['frontend','backend']:
   if sha256(p['pair'][component])!=p['pair'][component+'_sha256']:
    raise ValueError('Frozen full policy component changed')
 attempt=expected['attempt']
 if attempt not in [1,2,3]:raise ValueError('At most3 registered startup attempts')
 if attempt>1:
  previous=Path(expected['previous_attempt'])
  if not read(previous/'project_exit.json')['children_reaped']:
   raise ValueError('Prior owner not reaped')
  decision=read(previous/'startup_timeout_decision.json')
  if decision['student_actions']!=0 or decision['admitted_episodes']!=0:
   raise ValueError('Physical episodes cannot be retried')
  if any((previous/c['name']).exists() for c in plan['cases']):
   raise ValueError('Prior admission already consumed opportunity')
 return plan,freeze

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 plan,freeze=validate(a.output)
 atomic_json(a.output/'final_contract_admitted.json',dict(utc=time.time(),version=VERSION,
  freeze_path=plan['final_freeze_path'],freeze_sha256=sha256(plan['final_freeze_path']),
  policy=plan['final_policy_key'],unique_opportunities=8,expert_allowed=False))
 from tools.tight_evaluate import main as evaluate
 sys.argv=['tools.tight_evaluate','--output',str(a.output),'--allow-registered-heldout']
 evaluate()
if __name__=='__main__':main()
