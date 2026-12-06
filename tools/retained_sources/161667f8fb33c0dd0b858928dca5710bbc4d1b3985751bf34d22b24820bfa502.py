"""Completed collection09 census; reuse audits, read only missing small stage fields."""
import json,time,hashlib
from pathlib import Path
from collections import Counter
import h5py
import numpy as np
from tools.tight_collection_summary import held_recheck
from tools.tight_batch_throughput_report import summarize as throughput_summary

HERE=Path(__file__).resolve().parent
SESSION=HERE.parent.parent
ROOT=SESSION/'new_family_09'
PUBLIC=Path('/home/CNS2025331827/docs/bc+rl_RSS_continuous_vision_20261114/research_docs/evidence/tight_fresh_20261114/collection09_registration/final128.json')
OUT=HERE/'final128.json'
assert not OUT.exists() and not PUBLIC.exists()
started=time.time();bindings={}
def read(path):
    path=Path(path);raw=path.read_bytes()
    bindings[str(path)]=dict(sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
    return json.loads(raw)
plan=read(ROOT/'plan.json');raw=read(ROOT/'results.json');entries=read(ROOT/'correction_entries.json')
done=read(ROOT/'result.json');owner=read(ROOT/'owner_finished.json');cleanup=read(ROOT/'owner_group_cleanup.json')
assert done['software_complete'] and owner['software_complete'] and owner['returncode']==0
assert cleanup['live_descendants_exited'] and len(raw)==len(plan['cases'])==128
cases={c['name']:c for c in plan['cases']};index={r['case']:r['result'] for r in raw}
assert len(index)==128 and set(index)==set(cases)
a64=read(SESSION/'cpu_audits/collection09_A64_review_01/closed_A64.json')
b16=read(SESSION/'cpu_audits/collection09_B16_review_01/closed_B16.json')
target_semantics=read(PUBLIC.parents[1]/'target_observability_review/summary.json')['task']
cached_stages={r['case']:r for r in b16['A_same16_cases']+b16['B_cases']}
for r in a64['cases']:
    current=index[r['case']]
    assert r['accepted']==current.get('accepted_for_training',False)
    assert r['legal_expert_labels']==current.get('dagger',{}).get('expert_valid_ticks',0)
stages_keys=['legal_expert_controls','legal_expert_any_contact','legal_expert_two_fingers',
    'legal_expert_native_near_goal','legal_expert_native_alignment','legal_expert_native_lift']
fields=['dagger/expert_label_valid','diagnostics_before/successes','object_contact_force_w',
    'native_success_diagnostic/near_goal','native_alignment_condition','diagnostics_after/lifted_object']
numeric_reads=[];stage_reused=[];rows=[]
for record in raw:
    name=record['case'];r=record['result'];c=cases[name];d=r.get('dagger',{})
    assert r['software_complete'] and record['role']==c['role']
    accepted=bool(r.get('accepted_for_training'));switch=d.get('recovery_coverage',{}).get('switch_tick')
    row=dict(case=name,role=c['role'],family=c['spec']['family'],schedule=c['expansion_schedule'],
        legal=bool(r.get('legal')),accepted=accepted,steps=r.get('steps',0),student_controls=d.get('student_ticks',0),
        expert_controls=d.get('expert_ticks',0),valid_expert_controls=d.get('expert_valid_ticks',0),
        expert_success=bool(d.get('expert_takeover_success')),student_success=bool(d.get('student_autonomous_success')),
        switch_action_index=switch,native_reasons=r.get('reasons'))
    receipt=d.get('trigger_receipt')
    if receipt:
        row['first_student_held_completed_tick']=receipt.get('first_contact_height_window_end_completed_tick')
        row['causal_receipt']=receipt
    if c['expansion_schedule'] in ('held60','held120'):row['held_recheck']=held_recheck(c,r)
    if row['legal']:
        capture=r['dataset_capture'];async_capture=r['async_capture']
        assert async_capture['status']=='source_verified' and async_capture['dataset_capture']==capture
        assert capture['verified_source_fields']==185
    if accepted:
        e=entries[name]
        assert row['legal'] and row['expert_success'] and r['success'] and row['valid_expert_controls']>0
        assert e['episode']==name and e['family']==row['family'] and e['source_sha256']==r['dataset_capture']['sha256']
        assert all(e[k]==plan['pairs'][c['role']][k] for k in ('frontend_sha256','backend_sha256'))
        assert r['actual_exposure']['supervised_ticks']==row['valid_expert_controls']
        if name in cached_stages:
            old=cached_stages[name]
            assert old['accepted'] and old['labels']['legal_expert_ticks']==row['valid_expert_controls']
            stage_reused.append(name)
            row['accepted_action_stages']=[dict(native_goal_index_before_action=s['native_goal_index_before_action'],
                **{k:s[k] for k in stages_keys}) for s in old['stage_coverage']]
        else:
            p=ROOT/name/'numeric.h5';numeric_reads.append(dict(case=name,path=str(p),fields=fields))
            with h5py.File(p,'r') as f:
                t=f['episode/transition'];valid=t[fields[0]][:].astype(bool);stage=t[fields[1]][:]
                force=t[fields[2]][:];near=t[fields[3]][:].astype(bool);align=t[fields[4]][:].astype(bool);lift=t[fields[5]][:].astype(bool)
            assert len(valid)==r['steps'] and int(valid.sum())==row['valid_expert_controls']
            contact=np.linalg.norm(force,axis=-1)>.1;any_contact=contact.any(axis=(1,2));two=(contact.sum(-1)>=2).all(-1)
            row['accepted_action_stages']=[]
            for value in sorted(set(map(int,stage))):
                mask=valid&(stage==value)
                row['accepted_action_stages'].append(dict(native_goal_index_before_action=value,
                    legal_expert_controls=int(mask.sum()),legal_expert_any_contact=int((mask&any_contact).sum()),
                    legal_expert_two_fingers=int((mask&two).sum()),legal_expert_native_near_goal=int((mask&near).sum()),
                    legal_expert_native_alignment=int((mask&align).sum()),legal_expert_native_lift=int((mask&lift).sum())))
        assert sum(s['legal_expert_controls'] for s in row['accepted_action_stages'])==row['valid_expert_controls']
    rows.append(row)
assert {r['case'] for r in rows if r['accepted']}==set(entries)
def group(values):
    return dict(attempts=len(values),legal=sum(r['legal'] for r in values),
        takeovers=sum(r['expert_controls']>0 for r in values),expert_successes=sum(r['expert_success'] for r in values),
        accepted=sum(r['accepted'] for r in values),student_autonomous_successes=sum(r['student_success'] for r in values),
        accepted_legal_expert_actions=sum(r['valid_expert_controls'] for r in values if r['accepted']),
        all_valid_expert_actions=sum(r['valid_expert_controls'] for r in values),
        actual_expert_controls=sum(r['expert_controls'] for r in values),student_controls=sum(r['student_controls'] for r in values),
        distinct_attempted_families=len({r['family'] for r in values}),
        distinct_accepted_families=len({r['family'] for r in values if r['accepted']}))
def action_stages(values):
    buckets={}
    for r in values:
        for s in r.get('accepted_action_stages',[]):
            dst=buckets.setdefault(str(s['native_goal_index_before_action']),Counter())
            dst.update({k:s[k] for k in stages_keys})
    return {k:dict(v) for k,v in buckets.items()}
held=[r for r in rows if r['schedule'] in ('held60','held120')]
held_stats=dict(**group(held),categories=dict(Counter(r['held_recheck']['category'] for r in held)),
    first_student_held_observed=sum(r.get('first_student_held_completed_tick') is not None for r in held),
    min_delay_values=[60,120])
triggered=[r for r in rows if not r['schedule'].startswith('fixed')]
held_stats['other_trigger_population']=dict(attempts=len(triggered),legal=sum(r['legal'] for r in triggered),
    first_student_held_observed=sum(r.get('first_student_held_completed_tick') is not None for r in triggered),
    scope='Only configured contact0/held60/held120/near60 screens; fixed prefixes are excluded, not classified as never held.')
throughput=throughput_summary(ROOT,batch=True)
waves=read(ROOT/'wave_profiles.json')
profile=throughput['profile']
profile['verification_slot_wait_s']=sum(w['capture_writer']['verification_slot_wait_s'] for w in waves)
profile['verification_queue_wait_s']=sum(r['result'].get('async_capture',{}).get('profile',{}).get('verification_queue_wait_s',0) for r in raw)
profile['verified_captures']=sum(w['capture_writer']['verification_completed'] for w in waves)
profile['verification_failures']=sum(w['capture_writer']['verification_failed'] for w in waves)
profile['vision_real_images']=sum(w['vision_execution']['real_images'] for w in waves)
profile['vision_processed_images']=sum(w['vision_execution']['processed_images'] for w in waves)
outer_status=read(SESSION/'collect_cycle09_owner/owner_status.json')
cycle_started=read(SESSION/'collect_cycle09_owner/cycle_started.json')
definitions=[
    'All 128 registered opportunities remain in the denominator; illegal starts have no control actions and are not retries.',
    '52 expert recoveries are not student autonomous successes. Labels count actual valid expert controls after queue flush, not optimizer exposure.',
    '64 new initial families each have A and B opportunities; 128 trajectories are not 128 independent initial families. A/B use real A08/B06 complete students and separate batch RNG streams; no exact hidden-state pairing or causal policy comparison.',
    'Held12 is latest12 completed student transitions with >=2 fingers >0.1N in both120Hz samples and object height >=median student completed25..48+20mm. Old stable adds palm-relative1cm/0.2rad; native lift is a different original task condition.',
    'No held window, elapsed delay without a current held window, no takeover, native fall/drop, expert failure and native timeout are distinct; no-trigger is not proof that the object was dropped.',
    'Entry schedules are collection entrances, not action-stage labels. Fixed40/80 expert suffixes contain subsequent grasp, turn, alignment and insertion actions.',
    'Actual action stages use PRE-action native success count:0 preinsert pose,1 final pose50mm lower,2 release/retract before original retract_succeeded completion. These are native task stages, not a claim that every stage1 action physically inserts. Contact/two-finger/near/alignment/lift masks overlap; do not add them.',
    'Native subgoal advancement resets the original stage clock. Total control counts above601 are allowed without changing timeout; no manual timer reset was introduced.',
    'Final owner-to-owner throughput includes startup, rendering, complete student, recording, verification and admission. Worker timing overlaps and cannot be added to wall time; varying sources/schedules/concurrent work prevent a causal speed comparison.',
    'Only metadata and missing small numeric stage fields were read. Prior A64/B16 physical audits were reused; this export does not repeat185-field payload verification or full-HDF5, RGB, model or DINO hashing.']
script_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
report=dict(version='collection09_final_census_incremental_v1',complete=True,root=str(ROOT),started_utc=started,finished_utc=time.time(),
    summary=group(rows),by_role={role:group([r for r in rows if r['role']==role]) for role in ('A','B')},
    by_schedule={s:group([r for r in rows if r['schedule']==s]) for s in sorted({r['schedule'] for r in rows})},
    accepted_action_stages=action_stages(rows),accepted_action_stages_by_role={role:action_stages([r for r in rows if r['role']==role]) for role in ('A','B')},
    accepted_action_stages_by_schedule={s:action_stages([r for r in rows if r['schedule']==s]) for s in sorted({r['schedule'] for r in rows})},
    held_recheck=held_stats,old_stable_boundary_evidence_reused=dict(scope='A64 held60/120 completed audit; not extended to all B boundaries',
        held_summaries=a64['held_summaries'],previous_known_successful_boundary_not_old_stable_cases=5,corresponding_accepted_actions=763,
        interpretation='These five actual successful takeover boundaries fail old stable. This does not prove the old rule had no other opportunity anywhere in those trajectories.'),
    throughput=profile,cases=rows,bindings=bindings,script=dict(path=str(Path(__file__)),sha256=script_sha),
    source_commit=plan['source_commit'],source_pairs=plan['pairs'],source_selection=plan['source_selection'],
    registry=plan['training_expansion_registry'],batch=plan['batch'],backend=plan['execution_backend'],
    cleanup=cleanup,owner=owner,cycle_handoff=dict(status_at_export=outer_status,cycle_started=cycle_started,
        interpretation='Automatic next-cycle handoff observed; no training or evaluation completion inferred from its start.'),
    action_stage_audit=dict(reused_cases=stage_reused,new_numeric_reads=numeric_reads,
        numeric_files_opened=len(numeric_reads),fields_per_file=fields,no_numeric_payload_hash_recomputed=True),
    task_stage_semantics=target_semantics,definitions=definitions,simulator_starts=0,optimizer_updates_by_this_report=0,heldout_payloads_opened=0)
OUT.write_text(json.dumps(report,indent=2)+'\n')
public={k:report[k] for k in ['version','complete','root','summary','by_role','by_schedule','accepted_action_stages',
    'held_recheck','source_commit','source_selection','registry','batch','backend','definitions']}
public['evidence']=dict(private_report=dict(path=str(OUT),sha256=hashlib.sha256(OUT.read_bytes()).hexdigest()),script=report['script'],bindings=bindings)
public['source_pairs']={role:{k:v[k] for k in ['frontend','frontend_sha256','backend','backend_sha256']} for role,v in plan['pairs'].items()}
public['elapsed_and_throughput']={k:v for k,v in profile.items() if k not in ['writers']}
public['scope']=dict(reused_action_stage_cases=len(stage_reused),new_closed_small_numeric_reads=len(numeric_reads),
    complete_source_field_verification_from_collector_receipts=125,source_fields_per_capture=185,large_payload_hashes_recomputed=False,
    simulator_starts=0,report_optimizer_updates=0,automatic_cycle_stage_observed=outer_status['stage'],
    training_or_autonomy_completion_claim=False)
public['old_stable_boundary_evidence']=dict(A64_successful_held_boundaries_not_old_stable=5,accepted_actions=763,
    limitation='Actual boundary comparison only; not proof that old rules never had another opportunity; no new B boundary audit.')
PUBLIC.parent.mkdir(parents=True,exist_ok=True);PUBLIC.write_text(json.dumps(public,indent=2)+'\n')
print(json.dumps(dict(summary=report['summary'],held_recheck=held_stats,stages=report['accepted_action_stages'],
    primary_rates=profile['primary_rates'],private=str(OUT),public=str(PUBLIC),public_bytes=PUBLIC.stat().st_size,
    public_sha256=hashlib.sha256(PUBLIC.read_bytes()).hexdigest(),numeric_reads=len(numeric_reads)),indent=2))
