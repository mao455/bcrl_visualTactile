"""Audit the distinct fresh16-family development comparison; no new simulation."""
import json,time
from pathlib import Path
import h5py,numpy as np
from tools.ab_next_stage import ROOT,read
from tools.ab_next_report import compare_initial,quantiles
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import episode_metrics,paired_interval,write_csv
root=ROOT/'fresh_development16_20261204_01';reg=read(root/'registration.json')
transition=read(root/'transition.json');assert transition['finished_utc']
rows=[];timings={};summaries=[];paths={};intervals=[]
stages=['held12','held_near_hole60','first_native15mm_gate','native_cumulative10_first_subgoal']
for key,model in reg['models'].items():
 role=model['role'];variant=model['variant'];h=model['H'];k=model['K']
 attempts=[p for p in sorted(root.glob(key+'_attempt*')) if p.is_dir()]
 completed=[p for p in attempts if (p/'project_complete.json').exists()]
 assert len(completed)<=1,(key,completed)
 launched=[Path(a['root']) for a in transition['attempts'] if a['key']==key]
 batch=completed[0] if completed else launched[-1] if launched else root/(key+'_attempt01')
 attempts=launched;plan=read(batch/'plan.json')
 assert plan['pairs']=={role:model['pair']} and [c['spec']['seed'] for c in plan['cases']]==reg['seeds']
 for attempt in attempts:
  assert read(attempt/'project_exit.json')['children_reaped']
  intervals.append([read(attempt/'project_job_started.json')['utc'],read(attempt/'project_exit.json')['utc']])
  if attempt!=batch:
   assert read(attempt/'startup_timeout_decision.json')['student_actions']==0
   assert not any((attempt/c['name']).exists() for c in plan['cases'])
 for case in plan['cases']:
  path=batch/case['name'];r=read(path/'result.json') if (path/'result.json').exists() else {};seed=case['spec']['seed'];paths[(key,seed)]=path
  row=dict(key=key,role=role,variant=variant,H=h,K=k,seed=seed,path=str(path),software_complete=bool(r.get('software_complete')),legal=bool(r.get('legal')),success=bool(r.get('software_complete') and r.get('legal') and r.get('success')))
  if row['software_complete'] and row['legal']:
   ticks=r['steps'];counts=r['native_inference']['batch_observed_counts']
   with np.load(path/'plans.npz') as z:shape=list(z['plans'].shape)
   with h5py.File(path/'numeric.h5') as f:
    tr=f['episode/transition'];assert len(tr['step_id'])==ticks and not np.any(tr['expert_shadow_command'][:])
    assert bool(tr['native_success_diagnostic/complete'][:].any())==row['success'];stamps=tr['time_before_s'][:]
   assert not r['expert_shadow_computed'] and shape==[(ticks+k-1)//k,h,29]
   assert shape[0]==counts['plans']==r['planning_calls']
   assert ticks==counts['backend_updates']==counts['history_updates']==counts['robot_observations']==r['backend_calls']
   assert read(path/'actual_layout_admission.json')['passed']
   row.update(ticks=ticks,plans=shape[0],counts_verified=True,layout_verified=True,**episode_metrics(path))
   row['failure_stage']=('success' if row['success'] else 'before_stable_grasp' if not row['held12'] else
    'held_before_near60' if not row['held_near_hole60'] else 'near60_before_15mm' if not row['first_native15mm_gate'] else
    '15mm_before_first_subgoal' if not row['native_cumulative10_first_subgoal'] else 'after_first_subgoal')
   ts=read(path/'cadence_timing.json')['rows'];assert len(ts)==ticks;start=r['batch_execution']['global_start_tick']
   for t,stamp in zip(ts,stamps):
    slot=(key,batch.name,start+t['tick']);values={f:t[f] for f in ['controller_s','dino_s','observation_to_next_observation_s']}
    if slot not in timings:timings[slot]=dict(key=key,observed=0,active=t['active_lanes'],warm=True,planning=False,stamp=float(stamp),**values)
    v=timings[slot];assert v['stamp']==float(stamp) and v['controller_s']==values['controller_s'] and v['dino_s']==values['dino_s']
    v['observed']+=1;v['warm']&=t['tick']>=12;v['planning']|=t['planning'];v['observation_to_next_observation_s']=max(v['observation_to_next_observation_s'],values['observation_to_next_observation_s'])
  else:row['failure_stage']='technical_unknown' if not row['software_complete'] else 'illegal_initialization'
  rows.append(row)
 selected=[r for r in rows if r['key']==key];assert len(selected)==16
 summaries.append(dict(key=key,role=role,variant=variant,H=h,K=k,opportunities=16,worker_attempts=len(attempts),
  legal_complete=sum(r['software_complete'] and r['legal'] for r in selected),technical_unknown=sum(not r['software_complete'] for r in selected),
  illegal=sum(r['software_complete'] and not r['legal'] for r in selected),confirmed_success=sum(r['software_complete'] and r['legal'] and r['success'] for r in selected),
  successes=[r['seed'] for r in selected if r['success']],stages={s:sum(bool(r.get(s)) for r in selected) for s in stages},
  failures={s:sum(r['failure_stage']==s for r in selected) for s in sorted({r['failure_stage'] for r in selected})}))
incomplete_lane_timing_steps=sum(v['observed']!=v['active'] for v in timings.values())
latency=[]
for key in reg['models']:
 for phase in ['all','planning','ordinary']:
  selected=[v for v in timings.values() if v['key']==key and v['warm'] and v['observed']==v['active'] and (phase=='all' or v['planning']==(phase=='planning'))]
  latency.append(dict(key=key,phase=phase,unique_batch_steps=len(selected),**{f:quantiles([v[f] for v in selected]) for f in ['controller_s','dino_s','observation_to_next_observation_s']}))
pairs=[];comparisons=[]
for role in 'AB':
 a=[];b=[]
 for seed in reg['seeds']:
  old=next(r for r in rows if r['key']==role+'_parent' and r['seed']==seed);new=next(r for r in rows if r['key']==role+'_local' and r['seed']==seed)
  left,right=paths[(role+'_parent',seed)],paths[(role+'_local',seed)]
  available=all((p/'paired_initial_values.json').exists() for p in [left,right])
  pairs.append(dict(role=role,seed=seed,available=available,**(compare_initial(left,right) if available else {})))
  if old['software_complete'] and old['legal'] and new['software_complete'] and new['legal']:a.append(new['success']);b.append(old['success'])
 comparisons.append(dict(role=role,paired_local_minus_parent=paired_interval(a,b)))
merged=[]
for start,end in sorted(intervals):
 if merged and start<=merged[-1][1]:merged[-1][1]=max(end,merged[-1][1])
 else:merged.append([start,end])
out=root/'audit_v1';out.mkdir(exist_ok=True);write_csv(out/'episodes.csv',rows);atomic_json(out/'initial_pairs.json',pairs)
summary=dict(complete=True,utc=time.time(),summaries=summaries,comparisons=comparisons,timing=latency,
 initial_pairs=sum(x['available'] for x in pairs),initial_exact=sum(x.get('exact',False) for x in pairs),initial_within_1e5=sum(x.get('within_1e5',False) for x in pairs),incomplete_lane_timing_steps=incomplete_lane_timing_steps,
 owner_union_s=sum(b-a for a,b in merged),owner_intervals=intervals,all_attempts_reaped=True,final_test_opened=False,
 scope='Distinct newly registered16 development families; four frozen complete policies; do not pool repeated policy opportunities into independent families',
 comparison='Selected complete learned candidate versus original complete inherited parent, method contrast with learning/data/architecture differences declared in frozen selection, not single-factor causal inference',
 timing_scope='Unique synchronized batch steps; all active lanes tick>=12; nested timers not additive; includes waiting, not GPU hours')
atomic_json(out/'summary.json',summary);print(json.dumps(summary,ensure_ascii=False))
