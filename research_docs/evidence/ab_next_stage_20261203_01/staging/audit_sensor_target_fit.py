"""Full causal histories; compare sensor-suggested and executed targets separately."""
from contextlib import nullcontext
from pathlib import Path
import gc,json,time
import torch
from tools.ab_next_stage import ROOT,read
from visuotactile.compact import sha256
from visuotactile.models.native_dp import load_residual
from visuotactile.anchor_continue import residual_prediction
from visuotactile.sensor_feedback import attach_records
from visuotactile.sensor_target_supervision import attach
from visuotactile.local_feedback_adapter import measured_gate,CENTER_PROFILE
from visuotactile.training_resources import atomic_json
class CPU:
 def block(self):return nullcontext()
torch.set_num_threads(2);started=time.time();rows=[]
for role in 'AB':
 root=ROOT/f'sensor_target_r04_{role}_e60_attempt01';assert read(root/'project_exit.json')['children_reaped']
 rear=root/role/'backend'/role;reg=read(root/'registration.json');cfg=read(rear/'configuration.json')['residual_pair'];data=read(rear/'state_data/data.json');index=read(rear/'nominal/index.json');records={}
 for identity in data['splits']['train']+data['splits']['validation']:
  path=rear/'nominal'/(identity+'.pt');assert sha256(path)==index['episodes'][identity]['sha256'];records[identity]=torch.load(path,map_location='cpu',weights_only=False)
 attach_records(records,data,cfg['sensor_geometry']);attach(records,data,cfg['sensor_teacher_supervision'],cfg['sensor_geometry'])
 models={}
 for name,path in [('parent',reg['parent_backend']),('executed_center',ROOT/f'center_local_r04_{role}_e60_attempt01'/role/'backend'/role/'training/comparison_epoch_60.pt'),('sensor_target',rear/'training/comparison_epoch_60.pt')]:
  models[name]=load_residual(torch.load(path,map_location='cpu',weights_only=False),'cpu')
 models['parent'].requires_grad_(False)
 for identity,record in records.items():
  gate=measured_gate(record['sensor_geometry'],CENTER_PROFILE);valid=record['supervision_mask'];validation=identity in data['splits']['validation']
  predictions={name:residual_prediction(model,({k:v for k,v in record.items() if k!='sensor_geometry'} if name=='parent' else record),CPU()) for name,model in models.items()}
  assert torch.equal(predictions['parent'][gate==0],predictions['sensor_target'][gate==0])
  targets={'executed_original':record.get('executed_target_retained',record['target'])}
  if not validation:targets['unexecuted_sensor_teacher']=record['target']
  for variant,pred in predictions.items():
   for target_source,target in targets.items():
    for region,mask in [('all',valid),('gate_positive',valid&(gate>0)),('gate_zero',valid&(gate==0))]:
     if not mask.any():continue
     error=(pred-target)[mask];pd=pred[mask]-record['robot'][mask,58:87];td=target[mask]-record['robot'][mask,58:87]
     rows.append(dict(role=role,variant=variant,identity=identity,split='validation' if validation else 'train',target_source=target_source,region=region,ticks=int(mask.sum()),arm_mse_rad2=float(error[:,:7].square().mean()),hand_mse_rad2=float(error[:,7:].square().mean()),hand_delta_cos=float(torch.nn.functional.cosine_similarity(pd[:,7:],td[:,7:],dim=-1).mean())))
 del records,models;gc.collect()
summary=[]
for key in sorted({tuple(r[k] for k in ['role','variant','split','target_source','region']) for r in rows}):
 selected=[r for r in rows if tuple(r[k] for k in ['role','variant','split','target_source','region'])==key];n=sum(r['ticks'] for r in selected)
 summary.append(dict(zip(['role','variant','split','target_source','region'],key),ticks=n,**{m:sum(r[m]*r['ticks'] for r in selected)/n for m in ['arm_mse_rad2','hand_mse_rad2','hand_delta_cos']}))
assert not torch.cuda.is_initialized()
atomic_json(ROOT/'sensor_target_r04_fit_cpu.json',dict(complete=True,utc=time.time(),wall_s=time.time()-started,rows=rows,summary=summary,formal_updates=0,new_physics=0,zero_gate_commands_exact=True,scope='Conditional teacher-forced histories only; explicit target sources separate; validation original executed labels; not autonomous or causal improvement evidence'))
print(json.dumps(summary))
