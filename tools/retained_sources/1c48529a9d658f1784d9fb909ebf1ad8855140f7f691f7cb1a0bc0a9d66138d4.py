"""Compare complete policies on each frontend's own matched causal nominal history."""
from contextlib import nullcontext
from pathlib import Path
import gc,json,time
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
def main():
 torch.set_num_threads(2);started=time.time();rows=[];bindings=[];comparisons=[]
 for role in 'AB':
  parents={name:ROOT/f'{prefix}_local_{role}_e60_attempt01' for name,prefix in [('frozen_frontend125','frozen_feature_training01'),('adapted_frontend125','frontend_adapt12501')]}
  records={};models={};datasets={}
  for variant,root in parents.items():
   assert read(root/'project_exit.json')['children_reaped']
   rear=root/role/'backend'/role;cfg=read(rear/'configuration.json')['residual_pair'];data=read(rear/'state_data/data.json');index=read(rear/'nominal/index.json')
   checkpoint=rear/'training/comparison_epoch_60.pt';payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
   assert index['base_sha256']==payload['configuration']['base_sha256']==cfg['bases'][role]['sha256']
   assert sha256(cfg['bases'][role]['checkpoint'])==index['base_sha256']
   assert index['data_sha256']==sha256(rear/'state_data/data.json')
   records[variant]={};datasets[variant]=data
   for identity in data['splits']['train']+data['splits']['validation']:
    path=rear/'nominal'/(identity+'.pt');assert sha256(path)==index['episodes'][identity]['sha256']
    records[variant][identity]=torch.load(path,map_location='cpu',weights_only=False)
   attach_records(records[variant],data,cfg['sensor_geometry'])
   models[variant]=load_residual(payload,'cpu').requires_grad_(False)
   bindings.append(dict(role=role,variant=variant,checkpoint_sha256=sha256(checkpoint),frontend_sha256=index['base_sha256'],nominal_index_sha256=sha256(rear/'nominal/index.json'),data_sha256=index['data_sha256']))
  assert datasets['frozen_frontend125']==datasets['adapted_frontend125']
  assert bindings[-1]['frontend_sha256']!=bindings[-2]['frontend_sha256']
  data=datasets['adapted_frontend125'];new_ids=set(data['aggregation']['new_training_ids'])
  for identity in data['splits']['train']+data['splits']['validation']:
   old=records['frozen_frontend125'][identity];new=records['adapted_frontend125'][identity]
   for key in ['robot','target','supervision_mask','sensor_geometry','limits']:
    assert torch.equal(old[key],new[key]),(identity,key)
   split='validation6' if identity in data['splits']['validation'] else 'new_actual_suffixes' if identity in new_ids else 'old_train118'
   predictions={}
   for variant,model in models.items():
    rec=records[variant][identity];predictions[variant]=residual_prediction(model,rec,CPU())
    gate=measured_gate(rec['sensor_geometry'],CENTER_PROFILE);valid=rec['supervision_mask']
    for name,pred in [(variant,predictions[variant]),(variant+'_nominal',rec['base'])]:
     for region,mask in [('all',valid),('gate_positive',valid&(gate>0)),('gate_zero',valid&(gate==0))]:
      if not mask.any():continue
      target=rec['target'];error=(pred-target)[mask];pd=pred[mask]-rec['robot'][mask,58:87];td=target[mask]-rec['robot'][mask,58:87]
      rows.append(dict(role=role,variant=name,identity=identity,split=split,region=region,ticks=int(mask.sum()),arm_mse_rad2=float(error[:,:7].square().mean()),hand_mse_rad2=float(error[:,7:].square().mean()),hand_delta_cos=float(torch.nn.functional.cosine_similarity(pd[:,7:],td[:,7:],dim=-1).mean())))
   diff=(predictions['adapted_frontend125']-predictions['frozen_frontend125']).abs()
   comparisons.append(dict(role=role,identity=identity,split=split,frames=len(diff),command_max_abs_rad=float(diff.max()),nominal_max_abs_rad=float((new['base']-old['base']).abs().max())))
  del records,models;gc.collect()
 summary=[]
 keys=['role','variant','split','region']
 for key in sorted({tuple(r[k] for k in keys) for r in rows}):
  selected=[r for r in rows if tuple(r[k] for k in keys)==key];n=sum(r['ticks'] for r in selected)
  summary.append(dict(zip(keys,key),ticks=n,**{m:sum(r[m]*r['ticks'] for r in selected)/n for m in ['arm_mse_rad2','hand_mse_rad2','hand_delta_cos']}))
 assert not torch.cuda.is_initialized()
 atomic_json(ROOT/'frontend_adapt12501_trained_fit_cpu.json',dict(complete=True,utc=time.time(),wall_s=time.time()-started,rows=rows,summary=summary,bindings=bindings,command_comparisons=comparisons,formal_updates=0,new_physics=0,scope='Each full policy receives its own frontend matched plans/nominal and causal teacher-forced histories. Same actual observations, labels, masks and sensor geometry; no mismatched-plan comparison, no zero-gate command-preservation claim across changed frontends. Conditional fit is not autonomous improvement.'))
 print(json.dumps(summary))
if __name__=='__main__':main()
