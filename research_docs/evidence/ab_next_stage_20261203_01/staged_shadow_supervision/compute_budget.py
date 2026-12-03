"""Precompute matched actual supervised windows for a possible60pass overlay experiment."""
import importlib.util,time,json
from pathlib import Path
import torch
from tools.ab_next_stage import ROOT,read
from visuotactile.sensor_feedback import attach_records
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
stage=ROOT/'staging/shadow_supervision';s=importlib.util.spec_from_file_location('visuotactile.shadow_supervision',stage/'shadow_supervision.py');module=importlib.util.module_from_spec(s);s.loader.exec_module(module)
torch.set_num_threads(2);rows=[]
for role in 'AB':
 root=ROOT/f'center_local_r04_{role}_e60_attempt01'/role/'backend'/role;cfg=read(root/'configuration.json')['residual_pair'];data=read(root/'state_data/data.json');idx=read(root/'nominal/index.json');ids=data['splits']['train'];records={}
 for i in ids+data['splits']['validation']:
  p=root/'nominal'/(i+'.pt');assert sha256(p)==idx['episodes'][i]['sha256'];records[i]=torch.load(p,map_location='cpu',weights_only=False)
 attach_records(records,data,cfg['sensor_geometry']);report=module.attach(records,data,read(ROOT/'shadow_prefix_overlay_staged_v1/profile.json'))
 from visuotactile.local_feedback_adapter import measured_gate,CENTER_PROFILE
 masks={i:records[i]['supervision_mask'] for i in ids};eligible={i:masks[i]&(measured_gate(records[i]['sensor_geometry'],CENTER_PROFILE)>0) for i in ids};generator=torch.Generator().manual_seed(cfg['initialization_seed']);updates=0;positive=0;history=0;supervised=0;epochs=[]
 for epoch in range(1,61):
  order=[ids[i] for i in torch.randperm(len(ids),generator=generator).tolist()];start_updates=updates
  for offset in range(0,len(order),4):
   selected=order[offset:offset+4];length=max(len(masks[i]) for i in selected);mass=0;active=False
   for start in range(0,length,32):
    stop=min(start+32,length);n=sum(int(masks[i][start:stop].sum()) for i in selected);history+=sum(max(0,min(stop,len(masks[i]))-start) for i in selected)
    if n:mass+=n;supervised+=n;active|=any(bool(eligible[i][start:stop].any()) for i in selected)
    if mass and (mass>=128 or stop==length):updates+=1;positive+=int(active);mass=0;active=False
   assert mass==0
  epochs.append(dict(epoch=epoch,updates=updates,epoch_updates=updates-start_updates))
 rows.append(dict(role=role,epochs=60,updates=updates,positive_eligible_windows=positive,zero_gate_windows=updates-positive,supervised_ticks=supervised,history_ticks=history,supervised_population=sum(int(x.sum()) for x in masks.values()),eligible_population=sum(int(x.sum()) for x in eligible.values()),epochs_detail=epochs))
assert rows[0]['updates']==rows[1]['updates'];atomic_json(stage/'budget.json',dict(staged=True,utc=time.time(),rows=rows,formal_updates=0,scope='Deterministic prospective window counts only; actual learning/receipts remain required. Same60fullpasses with extra1360suggestions changes optimizer count versus center baseline9311; do not call equal-update comparison.'))
print(json.dumps([{k:v for k,v in x.items() if k!='epochs_detail'} for x in rows]))
