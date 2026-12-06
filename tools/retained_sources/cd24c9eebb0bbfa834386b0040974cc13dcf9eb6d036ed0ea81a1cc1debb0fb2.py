"""Fixed C-only public32 evaluation; no B/V launch and no physical replacement."""
import copy,json,os,subprocess,sys,time
from pathlib import Path
from visuotactile.training_resources import atomic_json
from visuotactile.compact import sha256
from visuotactile.vitac_evaluation import launch,make_plan,sources,specifications
from visuotactile.vitac_report import episode_metrics,write_csv,paired_interval,wilson,initial_pair_error,episode_metric_inputs
PROJECT=Path.cwd();ROOT=PROJECT/'outputs/visuotactile/run/transdex_C_20261201_01'
def read(p):return json.loads(Path(p).read_text())
def begun(case):
 progress=case/'progress.json'
 if progress.exists() and read(progress).get('steps',read(progress).get('tick',0))>0:return True
 # An unreadable/incomplete numeric writer is not permission to repeat physics.
 p=case/'numeric.h5'
 if p.exists():
  try:
   import h5py
   with h5py.File(p) as f:
    return len(f['episode/transition/time_before_s'])>0
  except Exception:return True
 return False

def main():
 import torch
 reg=read(ROOT/'evaluation_registration.json');session=read(ROOT/'session.json')
 front=ROOT/'C/training/best.pt';rear=ROOT/'C/backend/B/training/best.pt'
 f=torch.load(front,map_location='cpu',weights_only=False);b=torch.load(rear,map_location='cpu',weights_only=False)
 assert f['epoch']==b['epoch']==60 and f['updates']==12360 and b['updates']==48720
 assert not f.get('disposable') and not b.get('disposable')
 assert b['configuration']['base_sha256']==sha256(front)
 assert read(ROOT/'audit/terminal_reload.json')['passed']
 old=read(PROJECT/'research_docs/evidence/vitacformer_execution_20261130_01/evaluation_registration.json')['configuration']['baseline']
 pair=dict(old,frontend=str(front.resolve()),backend=str(rear.resolve()),frontend_sha256=sha256(front),backend_sha256=sha256(rear))
 # A single already-training family checks real Kit wiring before public32.
 # Its task score never selects a checkpoint or changes the registered C.
 preflight=ROOT/'C_native_preflight'
 config=dict(template_batch=reg['template_batch'],execution_backend=reg['execution_backend'],roles=['C'])
 spec=specifications(session,[28817000],'train')[0]
 legal_preflight=False
 for trial in range(1,4):
  out=preflight/f'attempt{trial:02d}';owner=ROOT/'owners'/f'preflight{trial:02d}'
  if not out.exists():
   owner.mkdir(parents=True,exist_ok=False);ss=dict(session,resource_root=str(owner.resolve()))
   atomic_json(owner/'session.json',ss);make_plan(ROOT,out,ss,[spec],{'C':pair},config,test=False,roles=['C'])
   job=dict(version='tight_project_job_v1',operation='evaluate',resource_root=str(owner.resolve()),stages=[dict(entry='evaluate',args=['--output',str(out.resolve())])])
   atomic_json(owner/'job.json',job);launch([sys.executable,'-m','tools.tight_project','evaluate','--job',str((owner/'job.json').resolve())],out,ss,reg['limits'])
  result=out/f'C_{spec["seed"]}'/'result.json'
  if result.exists() and read(result).get('software_complete'):
   legal_preflight=bool(read(result).get('legal'));break
  if begun(result.parent):break
 if not legal_preflight:raise RuntimeError('Real C native preflight incomplete; preserve evidence and repair transport before public32')
 atomic_json(preflight/'complete.json',dict(legal=True,task_score_used_for_selection=False,result=str(result),scope='One training-family native software/transport check before public32',utc=time.time()))
 frozen=dict(orchestrator_sha256={str(p):sha256(p) for p in Path(__file__).resolve().parent.glob('*.py')},registration_sha256=sha256(ROOT/'evaluation_registration.json'),pairs={'C':pair},source_sha256=sources(),selection='fixed final epoch60 both stages',utc=time.time())
 base=ROOT/'final32';base.mkdir(exist_ok=True)
 if (base/'freeze.json').exists():
  prior=read(base/'freeze.json')
  for k in ('registration_sha256','pairs','source_sha256','orchestrator_sha256'):assert frozen[k]==prior[k],k
 else:atomic_json(base/'freeze.json',frozen)
 rows={};counts={s['family']:0 for s in reg['families']};attempts=[]
 for index in range(0,32,2):
  specs=reg['families'][index:index+2];pending=specs
  for attempt in range(1,4):
   if not pending:break
   out=base/f'wave{index//2:02d}_attempt{attempt:02d}';owner=ROOT/'owners'/out.name
   if out.exists():
    plan=read(out/'plan.json');assert [c['spec'] for c in plan['cases']]==pending
    if not (out/'worker_exit.json').exists():raise RuntimeError('Inspect prior incomplete owner before recovery '+str(out))
   else:
    owner.mkdir(parents=True,exist_ok=False)
    s=copy.deepcopy(session);s.update(resource_root=str(owner.resolve()),owned_worker_roots=[str(out.resolve())],authorization='User-authorized C-only public32 reassessment; historical B read-only')
    atomic_json(owner/'session.json',s)
    cfg=dict(template_batch=reg['template_batch'],execution_backend=reg['execution_backend'],roles=['C'])
    plan=make_plan(ROOT,out,s,pending,{'C':pair},cfg,test=True,roles=['C'])
    plan['cohort']='C reassessment of public B32; no new B opportunity'
    atomic_json(out/'plan.json',plan)
    job=dict(version='tight_project_job_v1',operation='evaluate',resource_root=str(owner.resolve()),stages=[dict(entry='evaluate',args=['--output',str(out.resolve()),'--allow-registered-heldout'])])
    atomic_json(owner/'job.json',job)
    launch([sys.executable,'-m','tools.tight_project','evaluate','--job',str((owner/'job.json').resolve())],out,s,reg['limits'])
   again=[]
   for case in plan['cases']:
    spec=case['spec'];key=spec['family'];counts[key]+=1;assert counts[key]<=3
    path=out/case['name']/'result.json'
    complete=path.exists() and read(path).get('software_complete')
    actions=begun(path.parent)
    if complete:
     result=read(path);metric=episode_metrics(path.parent) if result.get('legal') else dict(geometry_observed=False);reasons=result.get('reasons',{})
     row=dict(family=key,seed=spec['seed'],role='C',strict_success=bool(result.get('success') and result.get('legal')),software_complete=True,legal=bool(result.get('legal')),technical_incomplete=False,
      steps=result.get('steps'),timeout=bool(reasons.get('timeout')),fall=bool(reasons.get('fall')),other_physical_termination=bool(reasons.get('dropped') or reasons.get('hand_far')),preaction_collision_rejection=not bool(result.get('legal')),result_path=str(path),attempts=counts[key],**metric)
     oldcase=ROOT/'audit/historical_B'/str(spec['seed'])
     if (path.parent/'paired_initial_values.json').exists():
      check=initial_pair_error(path.parent,oldcase);atomic_json(path.parent/'historical_B_initial_check.json',check);row.update(initial_comparable=check['passed'],initial_max_error=check['maximum'])
     values=episode_metric_inputs(path.parent) if result.get('legal') else None
     if values is not None:
      row['final_native_subgoals']=int(values['after'][-1]);row['final_native_keypoint_m']=float(values['key'][-1])
      contacts=(__import__('numpy').linalg.norm(values['forces'],axis=-1)>.1).sum(-1).min(-1)
      final_held=bool(len(contacts)>=48 and (contacts[-12:]>=2).all() and (values['obj'][-12:,2]>=__import__('numpy').median(values['obj'][24:48,2])+.02).all())
      row['final_failure_stage']=('strict' if row['strict_success'] else 'post_first_subgoal' if row['final_native_subgoals'] else 'inside15mm' if row['final_native_keypoint_m']<=.015 else 'near60mm' if final_held and row['final_native_keypoint_m']<=.060 else 'held_outside60mm' if final_held else 'without_stable_hold')
     row['highest_achieved_stage']=('strict' if row['strict_success'] else 'post_first_subgoal' if row.get('native_cumulative10_first_subgoal') else 'inside15mm' if row.get('first_native15mm_gate') else 'near60mm' if row.get('held_near_hole60') else 'held' if row.get('held12') else 'before_hold' if row['legal'] else 'collision_rejected')
     rows[key]=row
    elif not actions and counts[key]<3:again.append(spec)
    else:rows[key]=dict(family=key,seed=spec['seed'],role='C',strict_success=False,software_complete=False,legal=False,technical_incomplete=True,steps=None,attempts=counts[key],result_path=str(path),physical_started=actions)
   attempts.append(dict(output=str(out),opportunity_counts=copy.deepcopy(counts),completed=len(rows)))
   atomic_json(base/'progress.json',dict(completed=len(rows),expected=32,attempts=attempts,utc=time.time()))
   pending=again
 ordered=[rows[s['family']] for s in reg['families']];assert len(ordered)==32
 historical={x['row']['family']:x['row'] for x in reg['historical_B']}
 for row in ordered:
  h=historical[row['family']];row['historical_B_success']=h['strict_success']=='True';row['paired_outcome']=('unpaired_technical_or_collision' if not row['legal'] else 'both_success' if row['strict_success'] and row['historical_B_success'] else 'C_only' if row['strict_success'] else 'B_only' if row['historical_B_success'] else 'both_failure')
 write_csv(base/'per_family.csv',ordered);atomic_json(base/'outcomes.json',ordered)
 historical={x['row']['family']:x['row'] for x in reg['historical_B']};paired=[r for r in ordered if r['legal'] and historical[r['family']]['legal']=='True']
 comparison=paired_interval([r['strict_success'] for r in paired],[historical[r['family']]['strict_success']=='True' for r in paired])
 report=dict(denominator=32,strict_success=sum(r['strict_success'] for r in ordered),historical_B_success=6,historical_B_denominator=32,
  legal=sum(r['legal'] for r in ordered),technical_incomplete=sum(r['technical_incomplete'] for r in ordered),paired=comparison,
  C_wilson95=wilson(sum(r['strict_success'] for r in ordered),32),stages={k:sum(bool(r.get(k)) for r in ordered) for k in ('held12','held_near_hole60','first_native15mm_gate','native_cumulative10_first_subgoal')},
  interpretation='Public benchmark reassessment; observable initial equality and cross-run limits must be audited separately; no matched new B run',utc=time.time())
 atomic_json(base/'complete.json',report);print(json.dumps(report),flush=True)
if __name__=='__main__':main()
