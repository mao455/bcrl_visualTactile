import json,time
import torch
from tools.ab_next_stage import ROOT,read
from visuotactile.native_data import visual_records
from visuotactile.anchor_sampling import planning_anchors,labels,supervision_rows
from visuotactile.training_resources import atomic_json
from visuotactile.compact import sha256
results=[]
for role,horizon in [('A',24),('B',12)]:
    root=ROOT/f'front_geometry_{role}_e60_attempt01'
    assert not torch.cuda.is_initialized()
    dr=root/role/'state_data';data=read(dr/'data.json')
    new=data['aggregation']['new_training_ids']
    records=visual_records(dr,new,'G00',device='cpu',target_window_contract='recovery_onset_commit12_v1')
    assert not torch.cuda.is_initialized()
    raw=(root/role/'training/learning.jsonl').read_bytes();lines=raw.splitlines(keepends=True)
    rows=[json.loads(x) for x in lines if x.endswith(b'\n')]
    new=data['aggregation']['new_training_ids']
    report=[]
    for identity in new:
        record=records[identity];mask,_=supervision_rows(record);anchors=planning_anchors(record)
        _,valid=labels(record,anchors,horizon)
        indices=anchors[:,None]+torch.arange(horizon)
        selected=indices[valid].unique();covered=torch.zeros_like(mask);covered[selected]=True
        assert torch.equal(mask,covered),'Legal correction ticks missing native-grid supervision'
        visits=[(n+1,v) for n,row in enumerate(rows) for v in row['visits'] if v['episode']==identity]
        assert all(v['anchors']==len(anchors) and v['target_ticks']==int(valid.sum()) for _,v in visits)
        report.append(dict(identity=identity,legal_ticks=int(mask.sum()),unique_supervised_ticks=len(selected),
            slots_per_visit=int(valid.sum()),anchors=len(anchors),completed_optimizer_visits=len(visits),
            minimum_distinct_updates_per_legal_tick=len(visits),optimizer_ids=[n for n,_ in visits]))
    assert len(report)==6 and sum(x['legal_ticks'] for x in report)==1160
    results.append(dict(role=role,H=horizon,logged_updates=len(rows),new_legal_ticks=1160,
        source_data_sha256=sha256(dr/'data.json'),new_corrections=report))
out=ROOT/'front_geometry_exposure_live.json'
atomic_json(out,dict(utc=time.time(),complete_learning=False,roles=results,
    scope='CPU replay of exact current native-grid target masks plus actual completed B2 update receipts; all6 new sources covered; live snapshot, not final60-epoch claim'))
print(json.dumps(dict(path=str(out),roles=[dict(role=x['role'],updates=x['logged_updates'],min_new_tick_exposure=min(v['minimum_distinct_updates_per_legal_tick'] for v in x['new_corrections'])) for x in results])))
