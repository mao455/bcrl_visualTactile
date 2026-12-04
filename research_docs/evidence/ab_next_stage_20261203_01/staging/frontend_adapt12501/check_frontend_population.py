"""Read-only coverage audit of the prospective frontend dataset; no new learning."""
import json,time,torch
from tools.ab_next_stage import ROOT,read
from visuotactile.compact import sha256
from visuotactile.native_data import visual_records
from visuotactile.target_windows import with_target_window
from visuotactile.anchor_sampling import planning_anchors,labels
from visuotactile.training_resources import atomic_json
torch.set_num_threads(2);data_root=ROOT/'sensor_takeover01_attempt01/learning_data_attempt01';rows=[]
for role,h in [('A',24),('B',12)]:
 data=read(data_root/role/'state_data/data.json');ids=data['splits']['train'];prior=read(data_root/role/'continuation.json')
 records=with_target_window(visual_records(data_root/role/'state_data',ids,'G00',device='cpu'),prior['target_window_contract'])
 for identity in ids:
  record=records[identity];anchors=planning_anchors(record);_,valid=labels(record,anchors,h)
  indices=anchors[:,None]+torch.arange(h)[None];covered=torch.zeros(len(record['robot']),dtype=torch.bool)
  covered[indices[valid].long()]=True;mask=record['supervision_mask'].bool()
  assert not (covered&~mask).any()
  rows.append(dict(role=role,H=h,identity=identity,actual_frames=len(mask),legal_ticks=int(mask.sum()),anchors=len(anchors),valid_target_slots=int(valid.sum()),distinct_covered_ticks=int(covered.sum()),uncovered_legal_ticks=int((mask&~covered).sum())))
summary=[]
for role in 'AB':
 r=[x for x in rows if x['role']==role]
 summary.append(dict(role=role,training_sources=len(r),epochs=8,optimizer_updates=504,visits=1000,**{k:sum(x[k] for x in r) for k in ['actual_frames','legal_ticks','anchors','valid_target_slots','distinct_covered_ticks','uncovered_legal_ticks']}))
assert not torch.cuda.is_initialized()
atomic_json(ROOT/'frontend_adapt12501_prospective_population.json',dict(utc=time.time(),rows=rows,summary=summary,formal_updates=0,physics=0,selected=False,data_sha256={role:sha256(data_root/role/'state_data/data.json') for role in 'AB'},scope='Existing fixed12 training-anchor rule with actual-onset windows. A H24 target slots can overlap; distinct covered legal ticks reported separately. Prospective8pass budget, not learning receipts. No validation/final opened for selection.'))
print(json.dumps(summary))
