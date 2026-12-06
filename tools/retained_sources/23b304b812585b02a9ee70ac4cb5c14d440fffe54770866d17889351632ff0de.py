"""Exercise128-opportunity closure with startup recovery, exhaustion, partial failure and no dispatch."""
import importlib.util,json,tempfile,time
from pathlib import Path
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
stage=Path(__file__).parent;spec=importlib.util.spec_from_file_location('final_audit',stage/'audit_final.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
with tempfile.TemporaryDirectory(prefix='ab_final_bookkeeping_') as temp:
 root=Path(temp);dummy=root/'dummy';dummy.write_bytes(b'synthetic');selection=root/'selection.json';atomic_json(selection,dict(synthetic=True))
 keys=['A_original','A_candidate','B_original','B_candidate'];seeds=list(range(1000,1032));pair=dict(frontend=str(dummy),backend=str(dummy),frontend_sha256=sha256(dummy),backend_sha256=sha256(dummy))
 policies={k:dict(role=k[0],variant=k.split('_')[1],pair=pair,H=24,K=6) for k in keys};plans={};jobs=[];attempts=[];values={}
 for wave in range(4):
  for key in keys:
   attempted=2 if (key,wave)==('A_original',0) else 3 if (key,wave)==('B_original',0) else 0 if (key,wave)==('B_candidate',0) else 1
   cases=[dict(name=f'{key}_{s}',spec=dict(seed=s)) for s in seeds[wave*8:wave*8+8]]
   for number in [1,2,3]:
    out=root/f'{key}_wave{wave:02d}_attempt{number:02d}';out.mkdir();job=out/'job.json';atomic_json(job,dict(synthetic=True));atomic_json(out/'plan.json',dict(cases=cases));atomic_json(out/'session.json',dict(synthetic=True))
    plans[str(out)]=dict(sha256=sha256(out/'plan.json'),session_sha256=sha256(out/'session.json'),job=str(job),job_sha256=sha256(job),attempt=number,cases=cases)
    if number==1:jobs.append(dict(root=str(out),key=key,wave=wave))
    if number<=attempted:
     atomic_json(out/'project_job_started.json',dict(utc=number));atomic_json(out/'project_exit.json',dict(utc=number+1,children_reaped=True,exit_code=0));attempts.append(dict(root=str(out),exit_code=0))
     if number<attempted:atomic_json(out/'startup_timeout_decision.json',dict(student_actions=0,admitted_episodes=0,retry_eligible=True))
    if number==attempted:
     for i,c in enumerate(cases):
      known=not ((key,wave)==('B_original',0) or ((key,wave)==('A_candidate',0) and i>=3));illegal=wave>0 and i==7
      # Four policies * three later waves = twelve illegal opportunities.
      raw={} if not known else dict(software_complete=True,legal=not illegal,success=(i<2 if (key,wave)!=('A_candidate',0) else i==0))
      values[str(out/c['name'])]=dict(m.outcome(raw),path=str(out/c['name']),failure_stage='synthetic')
 transition=dict(finished_utc=time.time(),attempts=attempts);atomic_json(root/'transition.json',transition);atomic_json(root/'dispatch.json',dict(jobs=jobs))
 freeze=dict(total_unique_opportunities=128,seeds=seeds,selection_path=str(selection),selection_sha256=sha256(selection),source_sha256={},policies=policies,plans=plans)
 atomic_json(root/'freeze.json',freeze);atomic_json(root/'freeze.binding.json',dict(sha256=sha256(root/'freeze.json')))
 original=m.inspect_episode
 def inspect(path,policy,timings=None):
  return values.get(str(path),dict(m.outcome({}),path=str(path),failure_stage='technical_unknown')).copy()
 m.inspect_episode=inspect;m.audit(root);m.inspect_episode=original
 summary=m.read(root/'audit_v1/summary.json');totals={name:sum(p[name] for p in summary['policies'].values()) for name in ['opportunities','confirmed_success','legal_complete','physical_failures','technical_unknown','illegal']}
 assert totals==dict(opportunities=128,confirmed_success=27,legal_complete=95,physical_failures=68,technical_unknown=21,illegal=12),totals
 assert len(m.read(root/'audit_v1/attempts.json'))==16 and summary['initial_pairs_available']==0
 atomic_json(stage/'accounting_checks.json',dict(passed=True,synthetic_only=True,totals=totals,startup_recovery=True,three_attempt_exhaustion=True,active_partial_failure=True,undispatched_wave_retained=True,final_states_opened=False,new_physics=0))
 print(json.dumps(totals))
