"""Actual same-history full-pool fit and early-tick retention, CPU only."""
from contextlib import nullcontext
from pathlib import Path
import json,time,gc
import torch
from tools.ab_next_stage import ROOT,read
from visuotactile.models.native_dp import load_residual
from visuotactile.anchor_continue import residual_prediction
from visuotactile.offline_sensor_cache import resolve
from visuotactile.sensor_feedback import attach_records
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
class CPU:
 def block(self):return nullcontext()
torch.set_num_threads(2);assert not torch.cuda.is_initialized();rows=[];began=time.time()
new_ids={x['identity'] for x in read(ROOT/'correction_round03_attempt01/learning_data_attempt01/registration.json')['admission_receipts']}
for role in 'AB':
 root=ROOT/f'r03_frozen_new_{role}_attempt01';rear=root/role/'backend'/role;reg=read(root/'registration.json')
 cfg=read(rear/'configuration.json')['residual_pair'];data=read(rear/'state_data/data.json');index=read(rear/'nominal/index.json')
 records={}
 for identity in data['splits']['train']+data['splits']['validation']:
  p=rear/'nominal'/(identity+'.pt');assert sha256(p)==index['episodes'][identity]['sha256']
  records[identity]=torch.load(p,map_location='cpu',weights_only=False)
 attachment,_=resolve(cfg,cfg['sensor_geometry']);attach_records(records,data,attachment)
 paths=dict(parent=Path(reg['parent_backend']),new=rear/'training/last.pt',old=ROOT/f'r03_frozen_old_{role}_attempt01'/role/'backend'/role/'training/last.pt')
 for variant,path in paths.items():
  model=load_residual(torch.load(path,map_location='cpu',weights_only=False),device='cpu')
  digest=sha256(path)
  for identity,record in records.items():
   prediction=residual_prediction(model,record,CPU());valid=record['supervision_mask'];ticks=torch.arange(len(valid))
   group='validation' if identity in data['splits']['validation'] else 'new5' if identity in new_ids else 'old87'
   for window,mask in [('all',valid),('first120',valid&(ticks<120)),('after120',valid&(ticks>=120))]:
    n=int(mask.sum())
    if not n:continue
    error=(prediction-record['target'])[mask];prev=record['robot'][mask,58:87]
    pred_delta=prediction[mask]-prev;target_delta=record['target'][mask]-prev
    rows.append(dict(role=role,variant=variant,identity=identity,group=group,window=window,model_sha256=digest,legal_ticks=n,
     arm_mse_rad2=float(error[:,:7].square().mean()),hand_mse_rad2=float(error[:,7:].square().mean()),
     arm_delta_cos=float(torch.nn.functional.cosine_similarity(pred_delta[:,:7],target_delta[:,:7],dim=-1).mean()),
     hand_delta_cos=float(torch.nn.functional.cosine_similarity(pred_delta[:,7:],target_delta[:,7:],dim=-1).mean())))
  print(json.dumps(dict(role=role,variant=variant,wall_s=time.time()-began)),flush=True)
  del model;gc.collect()
 del records;gc.collect()
assert not torch.cuda.is_initialized();summary=[]
for role in 'AB':
 for variant in ['parent','new','old']:
  for group in ['old87','new5','validation']:
   for window in ['all','first120','after120']:
    v=[x for x in rows if (x['role'],x['variant'],x['group'],x['window'])==(role,variant,group,window)]
    n=sum(x['legal_ticks'] for x in v)
    if n:summary.append(dict(role=role,variant=variant,group=group,window=window,episodes=len(v),legal_ticks=n,
     **{key:sum(x[key]*x['legal_ticks'] for x in v)/n for key in ['arm_mse_rad2','hand_mse_rad2','arm_delta_cos','hand_delta_cos']}))
atomic_json(ROOT/'frozen_retention_cpu.json',dict(rows=rows,summary=summary,utc=time.time(),wall_s=time.time()-began,
 cpu_only=True,formal_updates=0,scope='All98 recorded causal histories under identical fixed nominal. first120 is an absolute tick window, not a grasp-phase label. Conditional fit only; no physics or counterfactual claim.'))
print(json.dumps(summary))
