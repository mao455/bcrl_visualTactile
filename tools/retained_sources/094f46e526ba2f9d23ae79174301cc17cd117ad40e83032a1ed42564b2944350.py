"""Publish only small closed B16 counters and bound numeric audit references."""
from pathlib import Path
import hashlib,json,time

HERE=Path(__file__).resolve().parent
REPO=Path.cwd()
OUT=REPO/'research_docs/evidence/tight_fresh_20261114/collection09_registration/B16.json'
assert not OUT.exists(), 'Preserve previously published evidence'
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
r=read(HERE/'closed_B16.json');s=read(HERE/'interpretation.json')
assert s['evidence']['closed_numeric_review_sha256']==sha(HERE/'closed_B16.json')
prefix='outputs/visuotactile/run/tight_fresh_20261114_06/cpu_audits/collection09_B16_review_01'
closed=[c for c in s['held_cases'] if c['takeover'] is not None]
boundary_keys=('completed_tick','native_goal_before','native_goal_after','native_clock_after','remaining_controls_if_no_subgoal',
    'held12','old_stable12','native_lift','object_current_goal_root_distance_m','object_current_goal_angle_deg','native_keypoint_max_distance_m',
    'native_near_goal','native_alignment')
group_keys=('opportunities','legal','illegal','expert_takeovers','expert_recoveries','accepted','accepted_legal_expert_actions')
initial=s['same_family_initial_observations'];long=s['fixed80_long_recovery']
payload=dict(version='collection09_closed_B_first16_public_v1',published_unix=time.time(),
    collection='outputs/visuotactile/run/tight_fresh_20261114_06/new_family_09',
    scope=dict(role='B',wave=4,seeds_inclusive=[28600000,28600015],cohort_complete=True,role_complete=False,
        whole_collection_complete=False,planned_whole_collection_opportunities=128,planned_B_opportunities=64,
        indexed_collection_rows_at_audit=80,source_policy='round06 B complete DP + backend',
        source_frontend_sha256=r['source_pairs']['B']['frontend_sha256'],source_backend_sha256=r['source_pairs']['B']['backend_sha256'],
        gpu_starts_by_this_audit=0,optimizer_updates_by_this_audit=0,active_HDF5_files_opened=0,
        rgb_payloads_opened=0,rgb_hashes_recomputed=0),
    summary=r['B_summary'],by_schedule={k:{key:v[key] for key in group_keys} for k,v in r['B_by_schedule'].items()},
    student_denominators=dict(native_metrics='15 legal student prefixes;1 illegal zero-action opportunity excluded.',
        held_and_old_stable='14 student prefixes with an available student-only median completed25..48 height reference; fixed40 unavailable.',
        autonomous_success='0; all8 task successes follow expert takeover and are not autonomous student successes.'),
    delayed_held=dict(opportunities=6,legal=6,actual_takeovers=2,expert_recoveries=2,accepted=2,
        legal_expert_actions=227,legal_expert_actions_by_native_goal_before={'0':78,'1':149},
        never_held_cases=[c['case'] for c in s['held_cases'] if c['classification']=='no_completed_held_window'],
        transient_held_without_delayed_takeover=dict(seed=28600005,held_completed_ticks_inclusive=[205,209],
            earliest_allowed_completed_tick=265,actual_takeover=False,native_terminal='timeout',native_fall=False,native_drop=False,
            first_held_root_distance_m=next(c for c in s['held_cases'] if c['seed']==28600005)['first_held']['object_current_goal_root_distance_m'],
            first_held_angle_deg=next(c for c in s['held_cases'] if c['seed']==28600005)['first_held']['object_current_goal_angle_deg'],
            interpretation='Current held12 never reappeared at or after265; no expert rescue of this missed state was performed.'),
        recovered_boundaries=[dict(case=c['case'],schedule=c['schedule'],first_held_completed_tick=c['first_held']['completed_tick'],
            earliest_allowed_completed_tick=c['earliest_allowed_completed_tick'],
            boundary={k:c['takeover'][k] for k in boundary_keys},
            nonheld_windows_after_first=c['nonheld_windows_after_first'],
            legal_expert_actions=c['legal_expert_actions'],legal_expert_actions_by_native_goal_before=c['legal_expert_actions_by_native_goal_before'],
            native_subgoal_completed_ticks=c['native_subgoal_completed_ticks']) for c in closed]),
    fixed80_long_recovery=dict(case=long['case'],total_controls=865,student_controls=80,expert_controls=785,
        expert_queue_flush_masked_controls=2,legal_expert_actions=783,share_of_this_B16_legal_expert_actions=long['share_of_B16_admitted_expert_actions'],
        takeover_boundary=long['student_boundary'],native_stage_limit_controls=601,
        native_subgoal_completed_ticks=[470,865],native_stage_clock_after_subgoals=[0,0],
        native_goal_before_action_coverage=long['native_goal_before_action_coverage'],
        interpretation=long['interpretation']),
    same_family_A_comparison=dict(scope='Closed A wave0, same16 registered families; does not replace the separateA64 report.',
        source_policy='round08 A complete DP + backend',source_frontend_sha256=r['source_pairs']['A']['frontend_sha256'],
        source_backend_sha256=r['source_pairs']['A']['backend_sha256'],
        summary={k:r['A_same16_summary'][k] for k in group_keys},
        saved_object_goal_hole_table_pose_equal_pairs=sum(x['object_goal_hole_table_poses_equal'] for x in initial),
        complete_saved_observable_state_equal_pairs=sum(x['all_observable_fields_equal'] for x in initial),
        per_pair_max_joint_difference_range_rad=[min(x['joint_max_absolute_difference_rad'] for x in initial),max(x['joint_max_absolute_difference_rad'] for x in initial)],
        palm_root_translation_difference_range_m=[min(x['palm_root_translation_difference_m'] for x in initial),max(x['palm_root_translation_difference_m'] for x in initial)],
        interpretation='All16 have identical registered initial configuration and saved object/goal/hole/table poses; actual joints, velocities and palms differ. No exact visible or hidden-state pairing, causal model ranking, or image equality is claimed.'),
    interpretation=[
        'Native lift, held12, old stable, native near/alignment, first subgoal and expert recovery are distinct. Missing an old stable/held window is not a native drop.',
        'CompletedN is the pre-action boundary for expert actionN, first completed expert transitionN+1; the actual two-step queue flush remains excluded from supervision.',
        'Delayed held60/120 supplied two real later-state expert recoveries, with330/348 controls left before any further stage reset. This small slice does not show120 is better than60.',
        'Goal0 root lies186mm above the hole root. Small root distance is neither arrival at the hole mouth nor native15mm keypoint success.',
        'Stage coverage is assigned by pre-action goal index. Contact/held/near counts overlap;395 phase1 actions are not395 contact or insertion actions.',
        'The long fixed80 rescue contributes31.4% of this slice labels; later training should audit family and stage exposure. Accepted actions are not optimizer visits.',
        'Retain early and delayed rescue coverage; transient held and never-held failures need separate treatment. Await the full preregistered cohort for schedule-level conclusions.'
    ],
    private_evidence={name:dict(path=prefix+'/'+name,sha256=sha(HERE/name)) for name in
        ('closed_B16.json','interpretation.json','audit.py','summarize.py','public_summary.py','stdout.log','stdout_retry01.log','summary_stdout.log')},
    inputs=dict(plan_sha256=r['evidence']['plan_sha256'],results_snapshot_sha256=r['evidence']['results_read_snapshot_sha256'],
        accepted_index_snapshot_sha256=r['evidence']['accepted_index_read_snapshot_sha256']),
    commands=dict(working_directory='development worktree containing the audited tools',
        actual_numeric_audit=f'PYTHONPATH=. python {prefix}/audit.py > {prefix}/stdout_retry01.log 2>&1',
        actual_compaction=f'python {prefix}/summarize.py > {prefix}/summary_stdout.log',
        public_projection=f'python {prefix}/public_summary.py',
        rerun_rule='Original scripts refuse existing result outputs. Copy audit.py and summarize.py into a NEW sibling cpu_audits directory and use new log paths; preserve original result receipts. Fixed16 seeds/waves remain hard-bound. Public projection refuses an existing B16.json.',
        preserved_startup_error='stdout.log records an initial missing PYTHONPATH import failure before HDF access; stdout_retry01.log is the successful5.52s CPU audit.'))
encoded=json.dumps(payload,indent=2)+'\n'
assert '/home/' not in encoded
OUT.write_text(encoded)
print(json.dumps(dict(path=str(OUT.relative_to(REPO)),bytes=OUT.stat().st_size,sha256=sha(OUT)),indent=2))
