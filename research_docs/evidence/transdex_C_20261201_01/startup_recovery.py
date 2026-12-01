"""Registered technical recovery for C cases with no prior reset or action."""
import copy,json,sys,time
from pathlib import Path
import numpy as np
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_evaluation import make_plan,sources
from visuotactile.vitac_report import episode_metrics,episode_metric_inputs,initial_pair_error,paired_interval,wilson,write_csv
from c_owned_launch import launch
from evaluate_C import begun
ROOT=Path('outputs/visuotactile/run/transdex_C_20261201_01').resolve()
def read(p):return json.loads(Path(p).read_text())

def main():
 base=ROOT/'final32';cfg=read(ROOT/'evaluation_registration.json');recovery=read(ROOT/'startup_recovery_registration.json')
 original=read(base/'freeze.json');assert original['source_sha256']==sources()
 pair=original['pairs']['C'];assert sha256(pair['frontend'])==pair['frontend_sha256'] and sha256(pair['backend'])==pair['backend_sha256']
 session=read(ROOT/'session.json');assert session['deadline']==recovery['original_deadline']
 rows={x['family']:x for x in read(base/'initial_attempts_outcomes.json')}
 target=base/'startup_recovery01';target.mkdir(exist_ok=False)
 atomic_json(target/'freeze.json',dict(pairs=original['pairs'],source_sha256=sources(),recovery_registration_sha256=sha256(ROOT/'startup_recovery_registration.json'),source_scripts={p.name:sha256(p) for p in Path(__file__).parent.glob('*.py')},utc=time.time()))
 for index in range(0,len(recovery['families']),2):
  pending=recovery['families'][index:index+2]
  for attempt in range(4,7):
   if not pending:break
   out=target/f'wave{(index+12)//2:02d}_attempt{attempt:02d}';owner=ROOT/'owners'/('recovery_'+out.name);owner.mkdir(exist_ok=False)
   s=copy.deepcopy(session);s['resource_root']=str(owner);atomic_json(owner/'session.json',s)
   plan=make_plan(ROOT,out,s,pending,{'C':pair},dict(template_batch=cfg['template_batch'],execution_backend=cfg['execution_backend'],roles=['C']),test=True,roles=['C'])
   plan.update(cohort='C startup-only process supervision recovery; original32 unchanged',protocol_deviation=str(ROOT/'startup_recovery_registration.json'));atomic_json(out/'plan.json',plan)
   job=dict(version='tight_project_job_v1',operation='evaluate',resource_root=str(owner),stages=[dict(entry='evaluate',args=['--output',str(out),'--allow-registered-heldout'])]);atomic_json(owner/'job.json',job)
   launch([sys.executable,'-m','tools.tight_project','evaluate','--job',str(owner/'job.json')],out,s,recovery['limits'])
   again=[]
   for case in plan['cases']:
    spec=case['spec'];path=out/case['name']/'result.json';prior=rows[spec['family']]
    if path.exists() and read(path).get('software_complete'):
     result=read(path);legal=bool(result.get('legal'));metric=episode_metrics(path.parent) if legal else dict(geometry_observed=False);reasons=result.get('reasons',{})
     row=dict(family=spec['family'],seed=spec['seed'],role='C',strict_success=bool(result.get('success') and legal),software_complete=True,legal=legal,technical_incomplete=False,
      steps=result.get('steps'),timeout=bool(reasons.get('timeout')),fall=bool(reasons.get('fall')),other_physical_termination=bool(reasons.get('dropped') or reasons.get('hand_far')),preaction_collision_rejection=not legal,result_path=str(path),attempts=attempt,startup_recovery=True,**metric)
     if (path.parent/'paired_initial_values.json').exists():
      check=initial_pair_error(path.parent,ROOT/'audit/historical_B'/str(spec['seed']));atomic_json(path.parent/'historical_B_initial_check.json',check);row.update(initial_comparable=check['passed'],initial_max_error=check['maximum'])
     v=episode_metric_inputs(path.parent) if legal else None
     if v is not None:
      row['final_native_subgoals']=int(v['after'][-1]);row['final_native_keypoint_m']=float(v['key'][-1]);contact=(np.linalg.norm(v['forces'],axis=-1)>.1).sum(-1).min(-1)
      held=bool(len(contact)>=48 and (contact[-12:]>=2).all() and (v['obj'][-12:,2]>=np.median(v['obj'][24:48,2])+.02).all())
      row['final_failure_stage']='strict' if row['strict_success'] else 'post_first_subgoal' if row['final_native_subgoals'] else 'inside15mm' if row['final_native_keypoint_m']<=.015 else 'near60mm' if held and row['final_native_keypoint_m']<=.060 else 'held_outside60mm' if held else 'without_stable_hold'
     row['highest_achieved_stage']='strict' if row['strict_success'] else 'post_first_subgoal' if row.get('native_cumulative10_first_subgoal') else 'inside15mm' if row.get('first_native15mm_gate') else 'near60mm' if row.get('held_near_hole60') else 'held' if row.get('held12') else 'before_hold' if legal else 'collision_rejected'
     rows[spec['family']]=row
    else:
     actions=begun(path.parent);prior.update(attempts=attempt,startup_recovery=True,result_path=str(path),physical_started=actions)
     if not actions and attempt<6:again.append(spec)
   pending=again
   atomic_json(target/'progress.json',dict(recovery_families_closed=sum(bool(x.get('startup_recovery')) and (x['software_complete'] or x['attempts']==6 or x.get('physical_started')) for x in rows.values()),legal=sum(x['legal'] for x in rows.values()),utc=time.time()))
 ordered=[rows[s['family']] for s in cfg['families']];historical={x['row']['family']:x['row'] for x in cfg['historical_B']}
 for row in ordered:
  h=historical[row['family']];row['historical_B_success']=h['strict_success']=='True';row['paired_outcome']='unpaired_technical_or_collision' if not row['legal'] else 'both_success' if row['strict_success'] and row['historical_B_success'] else 'C_only' if row['strict_success'] else 'B_only' if row['historical_B_success'] else 'both_failure'
 paired=[x for x in ordered if x['legal']];success=sum(x['strict_success'] for x in ordered)
 outcome=dict(denominator=32,strict_success=success,historical_B_success=6,historical_B_denominator=32,legal=len(paired),technical_incomplete=sum(x['technical_incomplete'] for x in ordered),
  paired=paired_interval([x['strict_success'] for x in paired],[x['historical_B_success'] for x in paired]),C_wilson95=wilson(success,32),
  stages={k:sum(bool(x.get(k)) for x in ordered) for k in ('held12','held_near_hole60','first_native15mm_gate','native_cumulative10_first_subgoal')},
  technical_recovery_protocol_deviation=True,initial_attempts_summary=str(base/'initial_attempts_complete.json'),unknown_as_failure=False,interpretation='Confirmed successes over registered32; technical unknowns retained; supplementary startup-only recovery exceeded original maximum3 attempts without repeating any known/uncertain physical episode',utc=time.time())
 atomic_json(base/'outcomes.json',ordered);write_csv(base/'per_family.csv',ordered);atomic_json(base/'complete.json',outcome);atomic_json(target/'complete.json',outcome)
 atomic_json(ROOT/'startup_recovery_complete.json',dict(utc=time.time(),outcome=outcome,training_updates_added=0,physical_failures_repeated=0,uncertain_starts_repeated=0));print(json.dumps(outcome),flush=True)
if __name__=='__main__':main()
