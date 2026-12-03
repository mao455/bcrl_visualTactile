"""Audit completed matched/H12 development; never dispatch or open final tests."""
import argparse,json
from pathlib import Path
import h5py,numpy as np
from tools.ab_next_report import ROOT,read,compare_initial,quantiles
from visuotactile.vitac_report import episode_metrics,paired_interval,write_csv
from visuotactile.training_resources import atomic_json

STAGES=['held12','held_near_hole60','first_native15mm_gate','native_cumulative10_first_subgoal']
def audit():
    rows=[];summaries=[];timings={};initial=[]
    for role,k in [('A',6),('B',3)]:
        horizon=24 if role=='A' else 12
        attempts=sorted(ROOT.glob(f'shadow_prefix_r04_eval_{role}_u9311_attempt*'))
        completed=[p for p in attempts if (p/'project_complete.json').exists()]
        assert len(completed)==1,(role,completed)
        batch=completed[0]
        for attempt in attempts:
            assert read(attempt/'project_exit.json')['children_reaped']
            if attempt!=batch:
                assert read(attempt/'startup_timeout_decision.json')['student_actions']==0
                assert not list(attempt.glob(role+'_development_*'))
        assert read(batch/'project_exit.json')['children_reaped']
        plan=read(batch/'plan.json');reference=[];candidate=[]
        for case in plan['cases']:
            path=batch/case['name'];result=read(path/'result.json');seed=case['spec']['seed']
            row=dict(role=role,H=horizon,K=k,seed=seed,path=str(path),
                software_complete=result.get('software_complete',False),legal=result.get('legal',False),
                success=bool(result.get('success')))
            if row['software_complete'] and row['legal']:
                ticks=result['steps'];counts=result['native_inference']['batch_observed_counts']
                with np.load(path/'plans.npz') as z:shape=list(z['plans'].shape)
                with h5py.File(path/'numeric.h5') as f:
                    tr=f['episode/transition'];native=bool(tr['native_success_diagnostic/complete'][:].any())
                    assert len(tr['step_id'])==ticks and np.all(tr['expert_shadow_command'][:]==0)
                    stamps=tr['time_before_s'][:]
                assert not result['expert_shadow_computed'] and native==row['success']
                assert shape==[(ticks+k-1)//k,horizon,29]
                assert counts['plans']==shape[0]==result['planning_calls']
                assert ticks==counts['backend_updates']==counts['history_updates']==counts['robot_observations']==result['backend_calls']
                assert read(path/'actual_layout_admission.json')['passed']
                row.update(ticks=ticks,plans=shape[0],counts_verified=True,layout_verified=True,**episode_metrics(path))
                row['failure_stage']=('success' if row['success'] else 'before_stable_grasp' if not row['held12'] else
                    'held_before_near60' if not row['held_near_hole60'] else 'near60_before_15mm' if not row['first_native15mm_gate'] else
                    '15mm_before_first_subgoal' if not row['native_cumulative10_first_subgoal'] else 'after_first_subgoal')
                ts=read(path/'cadence_timing.json')['rows'];assert len(ts)==ticks
                start=result['batch_execution']['global_start_tick']
                for t,stamp in zip(ts,stamps):
                    key=(batch.name,start+t['tick']);v={f:t[f] for f in ('controller_s','dino_s','observation_to_next_observation_s')}
                    if key not in timings:timings[key]=dict(role=role,K=k,observed=0,active=t['active_lanes'],warm=True,planning=False,stamp=float(stamp),**v)
                    e=timings[key];assert e['stamp']==float(stamp) and e['controller_s']==v['controller_s'] and e['dino_s']==v['dino_s']
                    e['observed']+=1;e['warm']&=t['tick']>=12;e['planning']|=t['planning']
                    e['observation_to_next_observation_s']=max(e['observation_to_next_observation_s'],v['observation_to_next_observation_s'])
                refbatch=Path(read(ROOT/'shadow_prefix_r04_learning_decision.json')['reference_eval_by_role'][role]);assert read(refbatch/'project_exit.json')['children_reaped']
                refcase=next(c for c in read(refbatch/'plan.json')['cases'] if c['role']==role and c['spec']['seed']==seed)
                refpath=refbatch/refcase['name'];ref=read(refpath/'result.json');row['reference_legal_complete']=bool(ref['software_complete'] and ref['legal']);row['reference_success']=bool(ref['success'])
                initial.append(dict(role=role,seed=seed,**compare_initial(path,refpath)))
                if ref['software_complete'] and ref['legal']:
                    reference.append(bool(ref['success']));candidate.append(row['success'])
            else:row['failure_stage']='technical_unknown' if not row['software_complete'] else 'illegal_initialization'
            rows.append(row)
        selected=[r for r in rows if r['role']==role];assert len(selected)==16
        summaries.append(dict(role=role,H=horizon,K=k,opportunities=len(selected),worker_attempts=len(attempts),
            startup_technical_attempts=len(attempts)-1,final_attempt=str(batch),
            legal_complete=sum(r['software_complete'] and r['legal'] for r in selected),
            technical_unknown=sum(not r['software_complete'] for r in selected),
            illegal=sum(r['software_complete'] and not r['legal'] for r in selected),
            confirmed_success=sum(r['success'] and r['legal'] and r['software_complete'] for r in selected),
            successes=[r['seed'] for r in selected if r['success']],
            stages={s:sum(bool(r.get(s,False)) for r in selected) for s in STAGES},
            failures={s:sum(r['failure_stage']==s for r in selected) for s in sorted({r['failure_stage'] for r in selected})},
            paired_reference='Selected complete same-architecture control with9311updates and only actually executed expert labels',
            paired=paired_interval(candidate,reference)))
    assert all(t['observed']==t['active'] for t in timings.values())
    latency=[]
    for role in ['A','B']:
        for phase in ['all','planning','ordinary']:
            selected=[v for v in timings.values() if v['role']==role and v['warm'] and (phase=='all' or v['planning']==(phase=='planning'))]
            latency.append(dict(role=role,phase=phase,unique_batch_steps=len(selected),
                **{f:quantiles([v[f] for v in selected]) for f in ['controller_s','dino_s','observation_to_next_observation_s']}))
    out=ROOT/'shadow_prefix_r04_audit_v1';out.mkdir(exist_ok=True)
    write_csv(out/'episodes.csv',rows);atomic_json(out/'initial_pairs.json',initial)
    cohorts=[]
    for role in 'AB':
        for cohort in ['old8','fresh8']:
            selected=[r for r in rows if r['role']==role and (r['seed']<291204000)==(cohort=='old8')]
            assert len(selected)==8
            paired=[r for r in selected if r['software_complete'] and r['legal'] and r.get('reference_legal_complete')]
            cohorts.append(dict(role=role,cohort=cohort,opportunities=8,legal_complete=sum(r['software_complete'] and r['legal'] for r in selected),technical_unknown=sum(not r['software_complete'] for r in selected),illegal=sum(r['software_complete'] and not r['legal'] for r in selected),confirmed_success=sum(r['success'] and r['legal'] and r['software_complete'] for r in selected),stages={s:sum(bool(r.get(s,False)) for r in selected) for s in STAGES},paired=paired_interval([r['success'] for r in paired],[r['reference_success'] for r in paired])))
    transition=read(ROOT/'shadow_prefix_r04_eval_transition01.json');assert transition['finished_utc']
    intervals=[(read(Path(a['root'])/'project_job_started.json')['utc'],read(Path(a['root'])/'project_exit.json')['utc']) for a in transition['attempts']];merged=[]
    for start,end in sorted(intervals):
        if merged and start<=merged[-1][1]:merged[-1][1]=max(end,merged[-1][1])
        else:merged.append([start,end])
    summary=dict(complete=True,cohorts=cohorts,all_attempts_reaped=True,owner_intervals=intervals,owner_union_s=sum(b-a for a,b in merged),summaries=summaries,timing=latency,initial_pairs=len(initial),
        initial_exact=sum(x['exact'] for x in initial),initial_within_1e5=sum(x['within_1e5'] for x in initial),
        final_test_opened=False,timing_scope='Each batch step once; all active lanes tick>=12; nested timers not additive; includes synchronization',
        comparison_scope='Same110 recorded sources, validation6, original frozen complete parents, chosen unchanged local architecture and initialization, same9311updates; add1360explicit unexecuted teacher suggestions on reliable student prefixes. Different58-59vs60label exposure and data masks are reported separately. All old executed labels, normalization, nominal, sensor estimator and deployment actions unchanged. No teacher inference, opened old8/fresh8 development only.')
    atomic_json(out/'summary.json',summary);print(json.dumps(summary,ensure_ascii=False))

if __name__=='__main__':
    audit()
