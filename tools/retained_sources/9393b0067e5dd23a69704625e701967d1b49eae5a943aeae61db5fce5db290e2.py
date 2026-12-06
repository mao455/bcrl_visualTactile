"""Conditioned history fits on old validation and separately marked new actual expert states."""
from contextlib import nullcontext
from pathlib import Path
import argparse,gc,json,time
import torch
from tools.ab_next_stage import ROOT,read
from visuotactile.compact import sha256
from visuotactile.models.native_dp import load_residual
from visuotactile.anchor_continue import residual_prediction
from visuotactile.sensor_feedback import attach_records
from visuotactile.local_feedback_adapter import measured_gate,CENTER_PROFILE
from visuotactile.training_resources import atomic_json
class CPU:
 def block(self):return nullcontext()
def main(candidate):
 torch.set_num_threads(2);started=time.time();rows=[];command_comparisons=[];parameter_comparisons=[]
 for role in 'AB':
  root=ROOT/f'frozen_feature_training01_local_{role}_e60_attempt01';rear=root/role/'backend'/role;reg=read(root/'registration.json');cfg=read(rear/'configuration.json')['residual_pair'];data=read(rear/'state_data/data.json');index=read(rear/'nominal/index.json');records={}
  if candidate:assert read(root/'project_exit.json')['children_reaped']
  for identity in data['splits']['train']+data['splits']['validation']:
   path=rear/'nominal'/(identity+'.pt');assert sha256(path)==index['episodes'][identity]['sha256'];records[identity]=torch.load(path,map_location='cpu',weights_only=False)
  attach_records(records,data,cfg['sensor_geometry']);models={}
  paths=[('parent',Path(reg['parent_backend'])),('unit125_direct',ROOT/f'sensor_takeover01_local_{role}_e60_attempt01'/role/'backend'/role/'training/comparison_epoch_60.pt')]
  if candidate:paths.append(('unit125_cached',rear/'training/comparison_epoch_60.pt'))
  for name,path in paths:models[name]=load_residual(torch.load(path,map_location='cpu',weights_only=False),'cpu').requires_grad_(False)
  if candidate:
   direct=models['unit125_direct'].state_dict();cached=models['unit125_cached'].state_dict()
   assert direct.keys()==cached.keys()
   parameter_comparisons.append(dict(role=role,inherited_exact=all(torch.equal(direct[k],cached[k]) for k in direct if not k.startswith('local_feedback_adapter.')),
    local_parameter_max_abs=max(float((direct[k]-cached[k]).abs().max()) for k in direct if k.startswith('local_feedback_adapter.'))))
   assert parameter_comparisons[-1]['inherited_exact']
  new_ids=set(data['aggregation']['new_training_ids'])
  for identity,record in records.items():
   gate=measured_gate(record['sensor_geometry'],CENTER_PROFILE);valid=record['supervision_mask'];split='validation6' if identity in data['splits']['validation'] else 'new_actual_suffixes' if identity in new_ids else 'old_train118'
   predictions={name:residual_prediction(model,({k:v for k,v in record.items() if k!='sensor_geometry'} if name=='parent' else record),CPU()) for name,model in models.items()}
   if candidate:
    diff=(predictions['unit125_cached']-predictions['unit125_direct']).abs()
    command_comparisons.append(dict(role=role,identity=identity,split=split,frames=len(diff),
     max_abs_rad=float(diff.max()),p95_abs_rad=float(torch.quantile(diff.flatten(),.95)),
     zero_gate_exact=torch.equal(predictions['unit125_cached'][gate==0],predictions['unit125_direct'][gate==0])))
   for variant,pred in predictions.items():
    if variant!='parent':assert torch.equal(pred[gate==0],predictions['parent'][gate==0])
    for region,mask in [('all',valid),('gate_positive',valid&(gate>0)),('gate_zero',valid&(gate==0))]:
     if not mask.any():continue
     target=record['target'];error=(pred-target)[mask];pd=pred[mask]-record['robot'][mask,58:87];td=target[mask]-record['robot'][mask,58:87]
     rows.append(dict(role=role,variant=variant,identity=identity,split=split,region=region,ticks=int(mask.sum()),arm_mse_rad2=float(error[:,:7].square().mean()),hand_mse_rad2=float(error[:,7:].square().mean()),hand_delta_cos=float(torch.nn.functional.cosine_similarity(pd[:,7:],td[:,7:],dim=-1).mean()),target_hand_change_rms=float(td[:,7:].square().mean().sqrt())))
  del records,models;gc.collect()
 summary=[]
 for key in sorted({tuple(r[k] for k in ['role','variant','split','region']) for r in rows}):
  selected=[r for r in rows if tuple(r[k] for k in ['role','variant','split','region'])==key];n=sum(r['ticks'] for r in selected)
  summary.append(dict(zip(['role','variant','split','region'],key),ticks=n,**{m:sum(r[m]*r['ticks'] for r in selected)/n for m in ['arm_mse_rad2','hand_mse_rad2','hand_delta_cos']}))
 assert not torch.cuda.is_initialized()
 atomic_json(ROOT/f'frozen_feature_training01_{"trained" if candidate else "parent"}_fit_cpu.json',dict(complete=True,utc=time.time(),wall_s=time.time()-started,rows=rows,summary=summary,parameter_comparisons=parameter_comparisons,command_comparisons=command_comparisons,formal_updates=0,new_physics=0,zero_gate_commands_exact=True,scope='Full causal teacher-forced history conditional fit. Original validation and new actual sensor-teacher corrective suffixes separately reported; original full118 kept; not autonomous or causal improvement. Full-training FP32 accumulation compared explicitly; no bitwise-equivalence claim.'))
 print(json.dumps(summary))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--candidate',action='store_true');a=p.parse_args();main(a.candidate)
