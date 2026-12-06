"""Audit all128 frozen final opportunities, including illegal/unknown outcomes.

No dispatch, selection, reset or model update. A missing outcome remains unknown.
"""
import argparse,json,time
from collections import Counter
from pathlib import Path
import h5py,numpy as np
from tools.ab_next_stage import ROOT,read
from tools.ab_next_report import compare_initial,quantiles
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import episode_metrics,paired_interval,wilson,write_csv
STAGES=['held12','held_near_hole60','first_native15mm_gate','native_cumulative10_first_subgoal']
FIELDS=['controller_s','dino_s','observation_to_next_observation_s']

def outcome(result):
 complete=result.get('software_complete') is True
 legal=complete and result.get('legal') is True
 success=legal and result.get('success') is True
 return dict(software_complete=complete,legal_complete=legal,confirmed_success=success,
  technical_unknown=not complete,illegal=complete and not legal)

def inspect_episode(path,policy,timings=None):
 path=Path(path);result=read(path/'result.json') if (path/'result.json').exists() else {}
 row=dict(path=str(path),**outcome(result));row['result_present']=bool(result)
 if not row['legal_complete']:
  row['failure_stage']='technical_unknown' if row['technical_unknown'] else 'illegal_initialization'
  return row
 ticks=result['steps'];h,k=policy['H'],policy['K'];counts=result['native_inference']['batch_observed_counts']
 assert result['planning_stride']==k and result['plan_hz']==60/k
 assert result['simulation_step_hz']==60 and result['residual_hz']==60 and result['physics_hz']==120
 assert result['complete_student_policy'] and result['checkpoint_sha256']==policy['pair']['backend_sha256']
 with np.load(path/'plans.npz') as saved:shape=list(saved['plans'].shape)
 assert shape==[(ticks+k-1)//k,h,29]
 assert counts['plans']==shape[0]==result['planning_calls']
 assert ticks==counts['backend_updates']==counts['history_updates']==counts['robot_observations']==result['backend_calls']
 with h5py.File(path/'numeric.h5') as f:
  tr=f['episode/transition'];native=bool(tr['native_success_diagnostic/complete'][:].any())
  assert len(tr['step_id'])==ticks and np.all(tr['expert_shadow_command'][:]==0)
  stamps=tr['time_before_s'][:]
 assert not result['expert_shadow_computed'] and native==row['confirmed_success']
 assert read(path/'actual_layout_admission.json')['passed']
 row.update(ticks=ticks,plans=shape[0],counts_verified=True,layout_verified=True,**episode_metrics(path))
 row['failure_stage']=('success' if row['confirmed_success'] else 'before_stable_grasp' if not row['held12'] else
  'held_before_near60' if not row['held_near_hole60'] else 'near60_before_15mm' if not row['first_native15mm_gate'] else
  '15mm_before_first_subgoal' if not row['native_cumulative10_first_subgoal'] else 'after_first_subgoal')
 if timings is not None:
  rows=read(path/'cadence_timing.json')['rows'];assert len(rows)==ticks
  start=result['batch_execution']['global_start_tick']
  for t,stamp in zip(rows,stamps):
   token=(str(path.parent),start+t['tick']);v={f:t[f] for f in FIELDS}
   if token not in timings:
    timings[token]=dict(policy_key=policy['key'],active=t['active_lanes'],observed=0,warm=True,planning=False,stamp=float(stamp),loop_min=v[FIELDS[-1]],**v)
   item=timings[token];assert item['stamp']==float(stamp)
   assert item['controller_s']==v['controller_s'] and item['dino_s']==v['dino_s']
   item['observed']+=1;item['warm']&=t['tick']>=12;item['planning']|=t['planning']
   item['loop_min']=min(item['loop_min'],v[FIELDS[-1]])
   item[FIELDS[-1]]=max(item[FIELDS[-1]],v[FIELDS[-1]])
 return row

def summarize(rows):
 n=len(rows);success=sum(r['confirmed_success'] for r in rows);legal=sum(r['legal_complete'] for r in rows);unknown=sum(r['technical_unknown'] for r in rows)
 assert n==legal+unknown+sum(r['illegal'] for r in rows)
 return dict(opportunities=n,confirmed_success=success,confirmed_per_all=success/n if n else None,
  confirmed_indicator_wilson95=wilson(success,n) if n else None,legal_complete=legal,physical_failures=legal-success,
  success_per_legal=success/legal if legal else None,legal_wilson95=wilson(success,legal) if legal else None,
  technical_unknown=unknown,illegal=sum(r['illegal'] for r in rows),unknown_outcome_rate_bounds=[success/n,(success+unknown)/n] if n else None,
  stages={s:sum(bool(r.get(s)) for r in rows) for s in STAGES},failure_stages=dict(Counter(r['failure_stage'] for r in rows)))

def audit(root):
 root=Path(root).resolve();freeze=read(root/'freeze.json');transition=read(root/'transition.json')
 assert transition['finished_utc'] and sha256(root/'freeze.json')==read(root/'freeze.binding.json')['sha256']
 assert freeze['total_unique_opportunities']==128 and len(freeze['seeds'])==32
 assert sha256(freeze['selection_path'])==freeze['selection_sha256']
 for p,d in freeze['source_sha256'].items():assert sha256(p)==d,p
 for policy in freeze['policies'].values():
  for component in ['frontend','backend']:assert sha256(policy['pair'][component])==policy['pair'][component+'_sha256']
 attempts=transition['attempts'];dispatched={a['root']:a for a in attempts};intervals=[]
 assert len(dispatched)==len(attempts)
 for a in attempts:
  p=Path(a['root']);exit=read(p/'project_exit.json');assert exit['children_reaped']
  assert a['exit_code']==exit['exit_code'] if 'exit_code' in exit else True
  intervals.append((read(p/'project_job_started.json')['utc'],exit['utc']))
 rows=[];timings={};paths={};attempt_rows=[]
 for initial in read(root/'dispatch.json')['jobs']:
  candidates=sorted([(Path(p),v) for p,v in freeze['plans'].items() if p.rsplit('_attempt',1)[0]==initial['root'].rsplit('_attempt',1)[0]],key=lambda x:x[1]['attempt'])
  launched=[(p,v) for p,v in candidates if str(p) in dispatched]
  assert [v['attempt'] for p,v in launched]==list(range(1,len(launched)+1))
  for p,v in candidates:
   assert sha256(p/'plan.json')==v['sha256'] and sha256(p/'session.json')==v['session_sha256'] and sha256(v['job'])==v['job_sha256']
   if str(p) not in dispatched:assert not any((p/c['name']).exists() for c in v['cases'])
  for p,v in launched[:-1]:
   d=read(p/'startup_timeout_decision.json');assert d['student_actions']==d['admitted_episodes']==0 and d['retry_eligible']
   assert not any((p/c['name']).exists() for c in v['cases'])
  selected=(launched[-1] if launched else candidates[0]);p,v=selected;key=initial['key'];policy=dict(freeze['policies'][key],key=key)
  for c in v['cases']:
   seed=c['spec']['seed'];assert (key,seed) not in paths and seed in freeze['seeds'];path=p/c['name'];paths[key,seed]=path
   row=inspect_episode(path,policy,timings);row.update(policy=key,role=policy['role'],variant=policy['variant'],H=policy['H'],K=policy['K'],seed=seed,attempts=len(launched))
   rows.append(row)
  attempt_rows.append(dict(policy=key,wave=initial['wave'],attempts=len(launched),selected_root=str(p),dispatched=bool(launched)))
 assert len(rows)==128 and set(paths)=={(k,s) for k in freeze['policies'] for s in freeze['seeds']}
 pairs=[];comparison=[]
 for role in 'AB':
  left=role+'_candidate';right=role+'_original';a={r['seed']:r for r in rows if r['policy']==left};b={r['seed']:r for r in rows if r['policy']==right}
  for seed in freeze['seeds']:
   ap,bp=paths[left,seed],paths[right,seed]
   present=all((p/'paired_initial_values.json').exists() for p in [ap,bp])
   pairs.append(dict(role=role,seed=seed,available=present,**(compare_initial(ap,bp) if present else {})))
  eligible=[s for s in freeze['seeds'] if a[s]['legal_complete'] and b[s]['legal_complete']]
  comparison.append(dict(role=role,eligible_legal_pairs=len(eligible),excluded_illegal_or_unknown=32-len(eligible),
   legal_paired=paired_interval([a[s]['confirmed_success'] for s in eligible],[b[s]['confirmed_success'] for s in eligible]),
   confirmed_indicator_paired=paired_interval([a[s]['confirmed_success'] for s in freeze['seeds']],[b[s]['confirmed_success'] for s in freeze['seeds']]),
   scope='Legal paired outcome comparison primary; all-opportunity indicator counts unknown as unconfirmed, not as known physical failure'))
 latency=[]
 for key in freeze['policies']:
  for phase in ['all','planning','ordinary']:
   selected=[v for v in timings.values() if v['policy_key']==key and v['warm'] and v['observed']==v['active'] and (phase=='all' or v['planning']==(phase=='planning'))]
   latency.append(dict(policy=key,phase=phase,unique_batch_steps=len(selected),**{f:quantiles([v[f] for v in selected]) for f in FIELDS}))
 merged=[]
 for start,end in sorted(intervals):
  if merged and start<=merged[-1][1]:merged[-1][1]=max(end,merged[-1][1])
  else:merged.append([start,end])
 summary=dict(complete=True,utc=time.time(),freeze_sha256=sha256(root/'freeze.json'),opportunities=128,
  policies={k:summarize([r for r in rows if r['policy']==k]) for k in freeze['policies']},comparisons=comparison,timing=latency,
  incomplete_lane_timing_steps=sum(t['observed']!=t['active'] for t in timings.values()),
  maximum_lane_loop_timer_spread_s=max((t[FIELDS[-1]]-t['loop_min'] for t in timings.values()),default=None),
  initial_pairs_available=sum(p['available'] for p in pairs),initial_pairs_exact=sum(p.get('exact',False) for p in pairs),
  initial_pairs_within_1e5=sum(p.get('within_1e5',False) for p in pairs),owner_intervals=intervals,
  owner_union_seconds=sum(b-a for a,b in merged),all_dispatched_owners_reaped=True,
  timing_scope='Unique physical batch steps, all active lanes present and warmed>=12ticks; nested synchronized timers not additive; no60Hz wall realtime claim',
  statistics_scope='Wilson intervals for binary confirmation indicator and legal-complete rate; unknown outcomes remain separate; paired conservative discordance intervals retained even for degenerate bootstrap; no hidden-state identity claim')
 out=root/'audit_v1';out.mkdir(exist_ok=False);write_csv(out/'episodes.csv',rows);atomic_json(out/'initial_pairs.json',pairs);atomic_json(out/'attempts.json',attempt_rows);atomic_json(out/'summary.json',summary)
 print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT/'final32_frozen_01');audit(p.parse_args().root)
