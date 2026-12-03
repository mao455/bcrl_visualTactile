"""Audit closed learned sensor feedback versus equal-update controls."""
import json
from pathlib import Path
import h5py,numpy as np
from tools.ab_next_stage import ROOT,read
from tools.ab_next_report import compare_initial,quantiles
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import episode_metrics,paired_interval,write_csv
STAGES=['held12','held_near_hole60','first_native15mm_gate','native_cumulative10_first_subgoal']

def main():
 rows=[];paths={};attempt_rows=[];times={}
 for role,k in [('A',6),('B',3)]:
  for variant in ['control','geometry']:
   attempts=sorted(ROOT.glob(f'sensor_eval_{role}_{variant}_e08_attempt*'))
   for p in attempts:
    assert read(p/'project_exit.json')['children_reaped'],p
    attempt_rows.append(dict(role=role,variant=variant,path=str(p),complete=(p/'project_complete.json').exists(),
      failure=read(p/'project_failure.json') if (p/'project_failure.json').exists() else None))
   for case in read(attempts[0]/'plan.json')['cases']:
    seed=case['spec']['seed'];found=[p/case['name'] for p in attempts if (p/case['name']/'result.json').exists()]
    legal=[p for p in found if read(p/'result.json').get('software_complete') and read(p/'result.json').get('legal')]
    assert len(legal)<=1,'Completed physical outcome retried'
    p=legal[0] if legal else found[-1] if found else None;r=read(p/'result.json') if p else {}
    row=dict(role=role,variant=variant,K=k,seed=seed,opportunity=True,path=str(p) if p else None,
      software_complete=bool(r.get('software_complete')),legal=bool(r.get('legal')),success=bool(r.get('software_complete') and r.get('legal') and r.get('success')))
    if legal:
     T=r['steps'];calls=r['native_inference']['batch_observed_counts']
     with np.load(p/'plans.npz') as z:assert z['plans'].shape==((T+k-1)//k,24,29)
     assert calls['plans']==r['planning_calls']==(T+k-1)//k
     assert calls['backend_updates']==calls['history_updates']==calls['robot_observations']==T==r['backend_calls']
     with h5py.File(p/'numeric.h5') as f:
      tr=f['episode/transition'];assert bool(tr['native_success_diagnostic/complete'][:].any())==row['success']
      assert len(tr['step_id'])==T and np.all(tr['expert_shadow_command'][:]==0)
     assert not r['expert_shadow_computed'] and read(p/'actual_layout_admission.json')['passed']
     row.update(ticks=T,counts_verified=True,layout_verified=True,**episode_metrics(p));paths[(role,variant,seed)]=p
     row['failure_stage']=('success' if row['success'] else 'before_stable_grasp' if not row['held12'] else
      'held_before_near60' if not row['held_near_hole60'] else 'near60_before_15mm' if not row['first_native15mm_gate'] else
      '15mm_before_first_subgoal' if not row['native_cumulative10_first_subgoal'] else 'after_first_subgoal')
     native=read(p/'native_inference_timing.json')
     if variant=='geometry':
      estimates=native['sensor_geometry']['rows'];assert len(estimates)==T and [x['tick'] for x in estimates]==list(range(T))
      condition=np.array([e['condition'] for e in estimates]);assert condition.shape==(T,52) and np.isfinite(condition).all()
      assert all(condition[i,-2]==float(e['quality']['lost']) and abs(condition[i,-1]-min(e['quality']['stale_ticks'],60)/60)<1e-6 for i,e in enumerate(estimates))
      row.update(sensor_estimates=T,sensor_lost=sum(e['quality']['lost'] for e in estimates),
       sensor_max_stale=max(e['quality']['stale_ticks'] for e in estimates),
       sensor_p50_s=quantiles([e['wall_s'] for e in estimates[12:]])['p50'],sensor_p95_s=quantiles([e['wall_s'] for e in estimates[12:]])['p95'])
     ts=read(p/'cadence_timing.json')['rows'];assert len(ts)==T
     start=r['batch_execution']['global_start_tick']
     for t in ts:
      key=(p.parent.name,start+t['tick']);v={f:t[f] for f in ['controller_s','dino_s','observation_to_next_observation_s']}
      if key not in times:times[key]=dict(role=role,variant=variant,K=k,warm=True,planning=False,observed=0,active=t['active_lanes'],**v)
      e=times[key];assert e['controller_s']==v['controller_s'] and e['dino_s']==v['dino_s'];e['observed']+=1
      e['warm']&=t['tick']>=12;e['planning']|=t['planning'];e['observation_to_next_observation_s']=max(e['observation_to_next_observation_s'],v['observation_to_next_observation_s'])
    else:row['failure_stage']='technical_unknown' if not row['software_complete'] else 'illegal_initialization'
    rows.append(row)
 assert len(rows)==32 and all(x['observed']==x['active'] for x in times.values())
 summaries=[];pairs=[];comparisons=[];latency=[]
 for role in ['A','B']:
  for variant in ['control','geometry']:
   selected=[r for r in rows if r['role']==role and r['variant']==variant]
   summaries.append(dict(role=role,variant=variant,opportunities=8,
    legal_complete=sum(x['software_complete'] and x['legal'] for x in selected),technical_unknown=sum(not x['software_complete'] for x in selected),
    illegal=sum(x['software_complete'] and not x['legal'] for x in selected),confirmed_success=sum(x['success'] for x in selected),
    successes=[x['seed'] for x in selected if x['success']],stages={s:sum(bool(x.get(s,False)) for x in selected) for s in STAGES},
    failures={s:sum(x['failure_stage']==s for x in selected) for s in sorted({x['failure_stage'] for x in selected})}))
   for phase in ['all','planning','ordinary']:
    selected_time=[x for x in times.values() if x['role']==role and x['variant']==variant and x['warm'] and (phase=='all' or x['planning']==(phase=='planning'))]
    latency.append(dict(role=role,variant=variant,phase=phase,**{f:quantiles([x[f] for x in selected_time]) for f in ['controller_s','dino_s','observation_to_next_observation_s']}))
  a=[];b=[]
  for seed in read(ROOT/'registration.json')['seeds']['development']:
   keys=[(role,v,seed) for v in ['control','geometry']]
   if all(k in paths for k in keys):
    pair=compare_initial(paths[keys[0]],paths[keys[1]]);pairs.append(dict(role=role,seed=seed,**pair))
    a.append(read(paths[keys[1]]/'result.json')['success']);b.append(read(paths[keys[0]]/'result.json')['success'])
  comparisons.append(dict(role=role,**paired_interval(a,b)))
 out=ROOT/'sensor_audit';out.mkdir(exist_ok=True);write_csv(out/'episodes.csv',rows)
 atomic_json(out/'initial_pairs.json',pairs);atomic_json(out/'attempts.json',attempt_rows)
 result=dict(summaries=summaries,comparisons=comparisons,latency=latency,
  initial_pairs=len(pairs),initial_pairs_exact=sum(x['exact'] for x in pairs),initial_pairs_within_1e5=sum(x['within_1e5'] for x in pairs),
  final_test_opened=False,scope='Same opened development families; actual completed learned policies; no expert takeover; unique opportunity denominator32')
 atomic_json(out/'summary.json',result);print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
