"""Independently audit actual authority and labels of the closed correction pilot."""
import json,time
import h5py,numpy as np
from tools.ab_next_stage import ROOT,read
COLLECTION=ROOT/'correction_round03_attempt01'
from tools.ab_next_report import compare_initial
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import write_csv


def main():
    rows=[];pairs=[];paths={};owners=[]
    registration=read(COLLECTION/'registration.json')
    expected={c['name']:c for c in registration['cases']}
    for role in 'AB':
        attempts=sorted(COLLECTION.glob(f'collect_{role}_attempt*'))
        completed=[p for p in attempts if (p/'project_complete.json').exists()]
        assert len(completed)==1,(role,completed)
        root=completed[0]
        for attempt in attempts:
            assert read(attempt/'project_exit.json')['children_reaped']
            if attempt!=root:
                decision=read(attempt/'startup_timeout_decision.json')
                assert decision['student_actions']==0 and decision['admitted_episodes']==0 and not list(attempt.glob('r03_*'))
        end=read(root/'project_exit.json');assert end['children_reaped']
        assert read(root/'project_complete.json')['stages']==1
        owners.append(dict(role=role,start=read(root/'project_job_started.json')['utc'],end=end['utc']))
        results=read(root/'results.json');assert len(results)==8
        entries=read(root/'correction_entries.json')
        for item in results:
            name=item['case'];case=expected[name];p=root/name;r=read(p/'result.json');d=r['dagger'];coverage=d['recovery_coverage']
            assert r['software_complete'] and r['legal'] and read(p/'actual_layout_admission.json')['passed']
            with h5py.File(p/'numeric.h5') as f:
                tr=f['episode/transition'];dg=tr['dagger'];valid=dg['expert_label_valid'][:].astype(bool)
                source=dg['control_source'][:];clean=dg['switch_clean'][:].astype(bool)
                assert len(valid)==r['steps'] and int(valid.sum())==d['expert_valid_ticks']
                assert np.all(~valid|((source==1)&clean)) and np.all(np.diff(source.astype(int))>=0)
                success=bool(tr['native_success_diagnostic/complete'][:].any());assert success==r['success']
                assert np.array_equal(dg['u_expert'][:][valid],dg['actual_applied'][:][valid])
                switched=bool((source==1).any());assert switched==bool(coverage['takeover_starts'])
                if switched:
                    switch=int(np.flatnonzero(source==1)[0]);first=int(np.flatnonzero(valid)[0])
                    assert switch==coverage['switch_tick'] and first==switch+2 and not valid[:first].any()
                else:assert not valid.any() and not d['expert_takeover_success']
            admitted=name in entries
            assert admitted==bool(r['accepted_for_training'])==bool(switched and success)
            if admitted:
                audit=read(p/'capture_audit.json');assert audit['passed'] and audit['valid_expert_ticks']==int(valid.sum())
                assert sha256(entries[name]['path'])==entries[name]['source_sha256']
            seed=case['spec']['seed'];paths[(role,seed)]=p
            rows.append(dict(role=role,case=name,seed=seed,path=str(p),ticks=r['steps'],legal=True,software_complete=True,
                trigger=json.dumps(case['dagger']['trigger'],sort_keys=True),switched=switched,expert_rescue=switched and success,
                unassisted_success=not switched and success,physical_failure=not success,
                switch_tick=coverage['switch_tick'],first_valid_tick=coverage['population']['first_valid_expert_tick'],
                valid_expert_ticks=int(valid.sum()),accepted_for_training=admitted,
                result_sha256=sha256(p/'result.json'),numeric_sha256=sha256(p/'numeric.h5')))
    for seed in registration['families']:
        a,b=paths[('A',seed)],paths[('B',seed)]
        if all((p/'paired_initial_values.json').exists() for p in [a,b]):
            pairs.append(dict(seed=seed,available=True,**compare_initial(a,b)))
        else:pairs.append(dict(seed=seed,available=False,reason='Collection did not emit paired_initial_values; no observable equality claim'))
    assert len(rows)==16
    assert {x['seed'] for x in rows}==set(registration['families'])
    summaries=[]
    for role in 'AB':
        selected=[r for r in rows if r['role']==role]
        summaries.append(dict(role=role,opportunities=8,legal_complete=8,technical_unknown=0,
            **{k:sum(x[k] for x in selected) for k in ['expert_rescue','unassisted_success','physical_failure','valid_expert_ticks','accepted_for_training']}))
    result=dict(utc=time.time(),summaries=summaries,owners=owners,
        completed_owner_sum_s=sum(x['end']-x['start'] for x in owners),collection_span_s=max(x['end'] for x in owners)-min(x['start'] for x in owners),
        initial_pairs=sum(x['available'] for x in pairs),initial_pairs_unavailable=sum(not x['available'] for x in pairs),initial_pairs_within_1e5=sum(x.get('within_1e5',False) for x in pairs),
        all_startup_attempts=[dict(path=str(p),start=read(p/'project_job_started.json')['utc'],end=read(p/'project_exit.json')['utc'],worker_started=bool((p/'run_started.json').exists()),admitted=bool(list(p.glob('r03_*/result.json')))) for r in 'AB' for p in COLLECTION.glob(f'collect_{r}_attempt*')],
        learning_started=False,admitted_corrections=sum(x['accepted_for_training'] for x in rows),admitted_ticks=sum(x['valid_expert_ticks'] for x in rows if x['accepted_for_training']),
        final_test_opened=False,scope='Training collection with registered expert triggers; expert rescues are not autonomous student successes; no exact hidden-state pairing claim')
    intervals=sorted((x['start'],x['end']) for x in result['all_startup_attempts']);merged=[]
    for start,end in intervals:
        if merged and start<=merged[-1][1]:merged[-1][1]=max(merged[-1][1],end)
        else:merged.append([start,end])
    result['collection_owner_union_s']=sum(end-start for start,end in merged)
    result['timing_scope']='All own collection owner intervals including two action-free startup failures; interval union excludes gaps, not GPU hours'
    result['corrects']='audit/summary.json used run_started as episode admission and labeled max-end/min-start as union; retained original receipt'
    out=COLLECTION/'audit_v2';out.mkdir(exist_ok=True);write_csv(out/'episodes.csv',rows)
    atomic_json(out/'initial_pairs.json',pairs);atomic_json(out/'summary.json',result)
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
