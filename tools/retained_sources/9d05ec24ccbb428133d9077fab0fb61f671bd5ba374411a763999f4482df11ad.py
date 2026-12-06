"""Final complete-learning provenance; no model evaluation or test-family access."""
import json,time
from pathlib import Path
from tools.ab_next_stage import ROOT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
front_audit=read(ROOT/'front_geometry_exposure_live.json')
rows=[];intervals=[]
for role,h,k in [('A',24,6),('B',12,3)]:
    parent=ROOT/f'front_geometry_{role}_e60_attempt01'
    front=parent/role/'training'
    rear=parent/role/'backend'/role/'training'
    done=read(front/'finished.json');rear_done=read(rear/'finished.json')
    assert read(parent/'project_exit.json')['children_reaped'] and read(parent/'project_complete.json')['stages']==5
    assert done['complete'] and done['epochs']==60 and done['updates']==2340
    assert rear_done['target_reached'] and rear_done['control_tick_epochs']==60 and rear_done['updates']==7441
    exposure=next(x for x in front_audit['roles'] if x['role']==role)
    assert exposure['logged_updates']==2340 and all(x['minimum_distinct_updates_per_legal_tick']==60 for x in exposure['new_corrections'])
    backend_audit=read(ROOT/f'front_geometry_rear_{role}_final_audit.json')
    assert backend_audit['final'] and backend_audit['minimum_distinct_updates']==backend_audit['maximum_distinct_updates']==60
    index=read(parent/role/'backend'/role/'nominal/index.json')
    pair=read(ROOT/f'front_geometry_eval_{role}_e60_attempt01/plan.json')['pairs'][role]
    assert pair['frontend_sha256']==sha256(front/'milestone_epoch_60.pt')==index['base_sha256']
    assert pair['backend_sha256']==sha256(rear/'comparison_epoch_60.pt')==backend_audit['checkpoint_sha256']
    assert index['planning_cadence']['planning_stride']==k and index['planning_cadence']['horizon']==h
    assert index['data_sha256']==sha256(parent/role/'state_data/data.json')
    from visuotactile.frontend_sensor import load
    profile=load(parent);assert profile is not None
    row=dict(frontend_sensor_geometry=profile,role=role,H=h,K=k,ddim=16,pair=pair,frontend_updates=2340,rear_updates=7441,
        frontend_epochs=60,rear_epochs=60,rear_supervised_ticks=rear_done['supervised_ticks'],
        rear_control_ticks=rear_done['control_ticks'],new_legal_correction_ticks=1160,
        minimum_distinct_front_updates_per_new_tick=60,minimum_distinct_rear_updates_per_new_tick=60,
        data_sha256=index['data_sha256'],statistics_sha256=index['statistics_sha256'],
        cache_index_sha256=sha256(parent/role/'backend'/role/'nominal/index.json'),
        normalizers_unchanged=True,cache_refreshed_from_new_frontend=True,children_reaped=True)
    rows.append(row)
    for attempt in ['attempt01']:
        root=ROOT/f'front_geometry_{role}_e60_{attempt}'
        begin=read(root/'project_job_started.json')['utc'];end=read(root/'project_exit.json')['utc']
        intervals.append(dict(role=role,attempt=attempt,root=str(root),start=begin,end=end,seconds=end-begin))
def union(values):
    merged=[]
    for a,b in sorted((x['start'],x['end']) for x in values):
        if merged and a<=merged[-1][1]:merged[-1][1]=max(merged[-1][1],b)
        else:merged.append([a,b])
    return sum(b-a for a,b in merged)
atomic_json(ROOT/'front_geometry_front_exposure_final.json',dict(front_audit,complete_learning=True,
    scope='Final native-grid frontend mask replay and successful-update receipts; every1160 new legal correction tick has60 distinct successful steps per role; rear audited separately'))
report=dict(complete=True,utc=time.time(),roles=rows,owner_intervals=intervals,
    learning_owner_union_seconds=union(intervals),
    recovery_owner_union_seconds=0.,
    learning_span_seconds=max(x['end'] for x in intervals)-min(x['start'] for x in intervals),
    failed_partial_epoch_updates_excluded=True,disposable_gate_updates_excluded=True,final_test_opened=False,
    timing_scope='CPU/GPU owner wall intervals including setup, cache, validation and waits; not GPU hours; disposable two-update gates excluded from formal training',
    task_scope='Current sensor-conditioned frontend learning cycle complete; autonomous development/independent final evaluation not implied')
atomic_json(ROOT/'front_geometry_training_complete.json',report)
print(json.dumps(dict(complete=True,roles=[{k:v for k,v in x.items() if k in ['role','H','K','frontend_updates','rear_updates']} for x in rows],
    owner_union_seconds=report['learning_owner_union_seconds'],recovery_union_seconds=report['recovery_owner_union_seconds'],span_seconds=report['learning_span_seconds'])))
