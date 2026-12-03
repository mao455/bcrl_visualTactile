"""Audit only this round's already opened cadence development episodes."""
import itertools
import json
from pathlib import Path
import numpy as np
import h5py
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import episode_metrics, paired_interval, write_csv

ROOT = Path('outputs/visuotactile/run/ab_next_stage_20261203_01')


def read(path):
    return json.loads(path.read_text())


def compare_initial(a, b):
    av, bv = [read(p/'paired_initial_values.json')['values'] for p in (a, b)]
    errors = {k: float(np.max(np.abs(np.asarray(v)-np.asarray(bv[k])))) for k, v in av.items()}
    return dict(exact=av == bv, maximum_absolute_error=max(errors.values()),
                within_1e5=max(errors.values()) <= 1e-5, errors=errors)


def quantiles(values):
    x = np.asarray(values)
    return dict(n=len(x), p50=float(np.median(x)), p95=float(np.percentile(x, 95)),
                maximum=float(x.max())) if len(x) else None


def main():
    rows, paths, timings, checks = [], {}, {}, []
    batches = sorted(ROOT.glob('cadence_k*_attempt01'))
    assert len(batches) == 6
    for batch in batches:
        assert read(batch/'project_exit.json')['children_reaped']
        plan = read(batch/'plan.json')
        for case in plan['cases']:
            p = batch/case['name']
            result = read(p/'result.json')
            role = case['name'][0]
            k, seed, ticks = result['planning_stride'], result['seed'], result['steps']
            key = (role, k, seed)
            assert key not in paths
            paths[key] = p
            numeric_success = None
            with h5py.File(p/'numeric.h5') as f:
                tr = f['episode/transition']
                numeric_success = bool(tr['native_success_diagnostic/complete'][:].any())
                times_before = tr['time_before_s'][:]
                assert len(tr['step_id']) == ticks
                assert not result['expert_shadow_computed']
                assert np.all(tr['expert_shadow_command'][:] == 0)
            with np.load(p/'plans.npz') as z:
                plan_shape = list(z['plans'].shape)
            counts = result['native_inference']['batch_observed_counts']
            expected = (ticks+k-1)//k
            verified = (result['planning_calls'] == expected == plan_shape[0] == counts['plans']
                        and result['backend_calls'] == ticks == counts['backend_updates']
                        and counts['history_updates'] == ticks == counts['robot_observations']
                        and plan_shape[1:] == [24, 29]
                        and result['success'] == numeric_success)
            assert verified, (str(p), counts, plan_shape)
            layout = read(p/'actual_layout_admission.json')
            assert layout['passed']
            row = dict(role=role, K=k, seed=seed, path=str(p), legal=result['legal'],
                       software_complete=result['software_complete'], success=result['success'],
                       ticks=ticks, plans=expected, backend_calls=ticks, counts_verified=verified,
                       layout_verified=layout['passed'], **episode_metrics(p))
            row['failure_stage'] = ('success' if row['success'] else
                'before_stable_grasp' if not row['held12'] else
                'held_before_near60' if not row['held_near_hole60'] else
                'near60_before_15mm' if not row['first_native15mm_gate'] else
                '15mm_before_first_subgoal' if not row['native_cumulative10_first_subgoal'] else
                'after_first_subgoal')
            rows.append(row)
            timing = read(p/'cadence_timing.json')['rows']
            assert len(timing) == ticks
            start = result['batch_execution']['global_start_tick']
            for t, stamp in zip(timing, times_before):
                token = (batch.name, start+t['tick'])
                values = {field:t[field] for field in ('controller_s','dino_s','observation_to_next_observation_s')}
                if token not in timings:
                    timings[token] = dict(K=k, active_lanes=t['active_lanes'],
                        warm=True, any_planning=False, stamp=float(stamp), observed_lanes=0, loop_min=values['observation_to_next_observation_s'], **values)
                event = timings[token]
                assert event['stamp'] == float(stamp)
                assert all(event[field] == values[field] for field in ('controller_s','dino_s'))
                event['observed_lanes'] += 1
                event['loop_min'] = min(event['loop_min'], values['observation_to_next_observation_s'])
                event['observation_to_next_observation_s'] = max(event['observation_to_next_observation_s'], values['observation_to_next_observation_s'])
                event['warm'] &= t['tick'] >= 12
                event['any_planning'] |= t['planning']
    assert all(t['observed_lanes']==t['active_lanes'] for t in timings.values())
    for seed in range(291203000,291203008):
        keys = [(role,k,seed) for role in ('A','B') for k in (12,6,3)]
        for a,b in itertools.combinations(keys,2):
            checks.append(dict(seed=seed,left=list(a[:2]),right=list(b[:2]),
                **compare_initial(paths[a],paths[b])))
    summaries = []
    stage_keys = ['held12','held_near_hole60','first_native15mm_gate','native_cumulative10_first_subgoal']
    for role in ('A','B'):
        for k in (12,6,3):
            selected = sorted([r for r in rows if r['role']==role and r['K']==k],key=lambda r:r['seed'])
            assert len(selected)==8
            summaries.append(dict(role=role,K=k,opportunities=8,
                legal_complete=sum(r['legal'] and r['software_complete'] for r in selected),
                technical_unknown=sum(not r['software_complete'] for r in selected),
                illegal=sum(r['software_complete'] and not r['legal'] for r in selected),
                confirmed_success=sum(r['success'] and r['legal'] and r['software_complete'] for r in selected),
                successes=[r['seed'] for r in selected if r['success']],
                stages={key:sum(r[key] for r in selected) for key in stage_keys},
                failures={stage:sum(r['failure_stage']==stage for r in selected)
                          for stage in sorted({r['failure_stage'] for r in selected})}))
    comparisons=[]
    for role in ('A','B'):
        base=sorted([r for r in rows if r['role']==role and r['K']==12],key=lambda r:r['seed'])
        for k in (6,3):
            candidate=sorted([r for r in rows if r['role']==role and r['K']==k],key=lambda r:r['seed'])
            comparisons.append(dict(role=role,K=k,reference_K=12,
                **paired_interval([r['success'] for r in candidate],[r['success'] for r in base])))
    timing_summary=[]
    for k in (12,6,3):
        for phase in ('all_warm','any_lane_planning','no_lane_planning'):
            selected=[r for r in timings.values() if r['K']==k and r['warm'] and
                      (phase=='all_warm' or r['any_planning']==(phase=='any_lane_planning'))]
            timing_summary.append(dict(K=k,phase=phase,unique_batch_steps=len(selected),
                **{field:quantiles([r[field] for r in selected])
                   for field in ('controller_s','dino_s','observation_to_next_observation_s')}))
    out=ROOT/'cadence_audit';out.mkdir(exist_ok=True)
    write_csv(out/'episodes.csv',rows)
    atomic_json(out/'summary.json',dict(opportunities=len(rows),summaries=summaries,comparisons=comparisons,
        initial_pairs=len(checks),initial_pairs_exact=sum(r['exact'] for r in checks),
        initial_pairs_within_1e5=sum(r['within_1e5'] for r in checks),timing=timing_summary,
        maximum_lane_timer_spread_s=max(t['observation_to_next_observation_s']-t['loop_min'] for t in timings.values()),
        timing_scope='Each physical batch step counted once; numeric global timestamps and shared controller/DINO timers agree. Loop timer was sampled inside the lane loop: maximum per-step value retained and attribution spread reported. Warm only when every active lane tick>=12. Planning when any active lane plans. Includes synchronization overhead; no hardware realtime claim.',
        stage_scope='Retrospective held12 diagnostic; native stage0 maximum keypoint60/15mm and cumulative10 first subgoal. Not a causal failure attribution.',
        inference='Development decisions only; 8 families cannot establish 80-90% success or reliable superiority.'))
    atomic_json(out/'initial_pairs.json',checks)
    print(json.dumps(dict(summaries=summaries,initial_pairs=len(checks),
        initial_exact=sum(r['exact'] for r in checks),initial_within=sum(r['within_1e5'] for r in checks),
        timing=timing_summary),ensure_ascii=False))


if __name__=='__main__':
    main()
