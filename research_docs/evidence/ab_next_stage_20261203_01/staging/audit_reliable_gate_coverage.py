"""Read-only coverage of current observed quality outside the center correction gate."""
import time,json
import torch,numpy as np
from pathlib import Path
from tools.ab_next_stage import ROOT,read
from visuotactile.local_feedback_adapter import measured_gate,CENTER_PROFILE
from visuotactile.vitac_report import episode_metrics
from visuotactile.training_resources import atomic_json
torch.set_num_threads(2);started=time.time();rows=[];dev=[]
rear=ROOT/'center_local_r04_A_e60_attempt01/A/backend/A';data=read(rear/'state_data/data.json')
cache={x['identity']:x for x in read(ROOT/'sensor_geometry_reinitialize_r04_v1/complete.json')['episodes']}
def counts(c,mask):
 old=measured_gate(c,CENTER_PROFILE);quality=(c[:,50]<.5)&(c[:,51]<=4/60.+1e-7);distance=c[:,38:50].reshape(-1,4,3).mean(1).norm(dim=-1)
 return dict(ticks=int(mask.sum()),center_positive=int((mask&(old>0)).sum()),reliable=int((mask&quality).sum()),added=int((mask&quality&(old==0)).sum()),added_far80=int((mask&quality&(distance>=.08)).sum()),lost_or_stale=int((mask&~quality).sum()))
for split in ['train','validation']:
 for identity in data['splits'][split]:
  record=torch.load(rear/'nominal'/(identity+'.pt'),map_location='cpu',weights_only=False)
  with np.load(cache[identity]['cache']) as z:c=torch.from_numpy(z['condition'].copy())
  rows.append(dict(identity=identity,split=split,**counts(c,record['supervision_mask'])))
for role in 'AB':
 for root in sorted(ROOT.glob(f'center_local_r04_eval_{role}_e60_attempt*')):
  if not (root/'project_exit.json').exists():continue
  for case in read(root/'plan.json')['cases']:
   p=root/case['name']
   if not (p/'result.json').exists():continue
   result=read(p/'result.json')
   if not result.get('software_complete') or not result.get('legal'):continue
   timing=read(p/'native_inference_timing.json');c=torch.tensor([x['condition'] for x in timing['sensor_geometry']['rows']]);m=episode_metrics(p);held=m['first_held_tick'];before=torch.arange(len(c))<(held if held is not None else len(c));all_mask=torch.ones(len(c),dtype=torch.bool)
   dev.append(dict(role=role,seed=case['spec']['seed'],success=result['success'],first_held_tick=held,all=counts(c,all_mask),before_retrospective_held=counts(c,before),after_retrospective_held=counts(c,~before)))
summary=[]
for split in ['train','validation']:
 s=[r for r in rows if r['split']==split];summary.append(dict(split=split,**{k:sum(r[k] for r in s) for k in s[0] if k not in ['identity','split']}))
assert not torch.cuda.is_initialized()
atomic_json(ROOT/'reliable_gate_coverage_cpu.json',dict(utc=time.time(),wall_s=time.time()-started,rows=rows,summary=summary,development=dev,formal_updates=0,new_physics=0,final_opened=False,scope='Quality gate from actual allowed sensor inputs; held is retrospective diagnostic only. Coverage does not establish useful supervision or autonomous benefit. No gate change installed.'))
print(json.dumps(summary))
