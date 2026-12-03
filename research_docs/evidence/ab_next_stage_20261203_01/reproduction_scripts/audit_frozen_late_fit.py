"""CPU replay of identical actual late-recovery histories through three trained rears."""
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
ids=[x['identity'] for x in read(ROOT/'correction_round03_attempt01/learning_data_attempt01/registration.json')['admission_receipts']]
for role in 'AB':
 root=ROOT/f'r03_frozen_new_{role}_attempt01';rear=root/role/'backend'/role;reg=read(root/'registration.json')
 cfg=read(rear/'configuration.json')['residual_pair'];data=read(rear/'state_data/data.json');index=read(rear/'nominal/index.json')
 records={}
 for identity in ids:
  p=rear/'nominal'/(identity+'.pt');assert sha256(p)==index['episodes'][identity]['sha256']
  records[identity]=torch.load(p,map_location='cpu',weights_only=False)
 attachment,_=resolve(cfg,cfg['sensor_geometry']);attach_records(records,data,attachment)
 paths=dict(parent=Path(reg['parent_backend']),new=rear/'training/last.pt',old=ROOT/f'r03_frozen_old_{role}_attempt01'/role/'backend'/role/'training/last.pt')
 for variant,path in paths.items():
  saved=torch.load(path,map_location='cpu',weights_only=False);model=load_residual(saved,device='cpu')
  assert saved['configuration']['base_sha256']==reg['frozen_frontend_sha256']
  for identity,record in records.items():
   prediction=residual_prediction(model,record,CPU());mask=record['supervision_mask'];error=(prediction-record['target'])[mask]
   previous=record['robot'][mask,58:87]
   target_delta=record['target'][mask]-previous;pred_delta=prediction[mask]-previous
   rows.append(dict(role=role,variant=variant,identity=identity,model_sha256=sha256(path),legal_ticks=int(mask.sum()),
    arm_mse_rad2=float(error[:,:7].square().mean()),hand_mse_rad2=float(error[:,7:].square().mean()),
    arm_delta_cos=float(torch.nn.functional.cosine_similarity(pred_delta[:,:7],target_delta[:,:7],dim=-1).mean()),
    hand_delta_cos=float(torch.nn.functional.cosine_similarity(pred_delta[:,7:],target_delta[:,7:],dim=-1).mean())))
  del model,saved;gc.collect()
assert not torch.cuda.is_initialized()
summary=[]
for role in 'AB':
 for variant in paths:
  values=[x for x in rows if x['role']==role and x['variant']==variant];n=sum(x['legal_ticks'] for x in values)
  summary.append(dict(role=role,variant=variant,legal_ticks=n,**{key:sum(x[key]*x['legal_ticks'] for x in values)/n for key in ['arm_mse_rad2','hand_mse_rad2','arm_delta_cos','hand_delta_cos']}))
atomic_json(ROOT/'frozen_late_fit_cpu.json',dict(rows=rows,summary=summary,utc=time.time(),wall_s=time.time()-began,
 cpu_only=True,formal_updates=0,scope='Five actual successful late expert suffixes, full recorded causal prefix and identical frozen nominal inputs. Conditional fit, not autonomous recovery or independent generalization.'))
print(json.dumps(summary))
