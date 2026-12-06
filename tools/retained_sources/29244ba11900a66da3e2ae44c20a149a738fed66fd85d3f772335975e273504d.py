"""Exercise exhausted and undispatched fresh-development opportunities without physics."""
import contextlib,io,json,runpy,tempfile,time
from pathlib import Path
from tools import ab_next_stage
from visuotactile.training_resources import atomic_json

stage=Path(__file__).parent
original=ab_next_stage.ROOT
try:
 with tempfile.TemporaryDirectory(prefix='ab_fresh_unknown_') as tmp:
  ab_next_stage.ROOT=Path(tmp);root=Path(tmp)/'fresh_development16_20261204_01';root.mkdir()
  seeds=list(range(1000,1016));models={};attempts=[]
  for key in ['A_parent','A_local','B_parent','B_local']:
   role,variant=key.split('_');models[key]=dict(role=role,variant=variant,H=24,K=6,pair={})
   # Three exhausted startup attempts for A_parent, no dispatch for the others.
   for attempt in range(1,4 if key=='A_parent' else 2):
    out=root/f'{key}_attempt{attempt:02d}';out.mkdir()
    atomic_json(out/'plan.json',dict(pairs={role:{}},cases=[dict(name=f'{role}_development_{s}',spec=dict(seed=s)) for s in seeds]))
    if key=='A_parent':
     attempts.append(dict(key=key,root=str(out)))
     atomic_json(out/'project_job_started.json',dict(utc=attempt))
     atomic_json(out/'project_exit.json',dict(utc=attempt+.5,children_reaped=True))
     atomic_json(out/'startup_timeout_decision.json',dict(student_actions=0,admitted_episodes=0))
  atomic_json(root/'registration.json',dict(models=models,seeds=seeds))
  atomic_json(root/'transition.json',dict(finished_utc=time.time(),attempts=attempts))
  with contextlib.redirect_stdout(io.StringIO()):runpy.run_path(str(stage/'audit.py'),run_name='__main__')
  result=json.loads((root/'audit_v1/summary.json').read_text())
  assert len(result['summaries'])==4
  assert sum(r['opportunities'] for r in result['summaries'])==64
  assert sum(r['technical_unknown'] for r in result['summaries'])==64
  assert sum(r['confirmed_success'] for r in result['summaries'])==0
  assert result['initial_pairs']==0 and result['all_attempts_reaped']
  atomic_json(stage/'unknown_accounting_checks.json',dict(passed=True,synthetic_only=True,opportunities=64,
   technical_unknown=64,confirmed_success=0,three_attempt_exhaustion=True,undispatched_retained=True,
   final_states_opened=False,physics_episodes=0))
  print('64/64 synthetic exhausted or undispatched opportunities retained as technical unknown.')
finally:ab_next_stage.ROOT=original
