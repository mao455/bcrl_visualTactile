"""Measure frozen-parent proposal overshoot on actual recorded training histories."""
import json,time
import numpy as np,torch
from tools.ab_next_stage import ROOT,read
from visuotactile.native_data import residual_batch
from visuotactile.models.native_dp import load_residual
from visuotactile.sensor_feedback import attach_records
from visuotactile.local_feedback_adapter import measured_gate
from visuotactile.training_resources import atomic_json

def stat(v):return dict(n=len(v),p50=float(np.quantile(v,.5)),p95=float(np.quantile(v,.95)),p99=float(np.quantile(v,.99)),maximum=float(np.max(v))) if len(v) else dict(n=0)

def main():
 torch.set_num_threads(2);started=time.time();rows=[];pop={};new_ids={x['identity'] for x in read(ROOT/'correction_round04_attempt01/learning_data_attempt02/registration.json')['admission_receipts']}
 for role in 'AB':
  root=ROOT/f'reinitialized_local_r04_{role}_e60_attempt03';assert read(root/'project_exit.json')['children_reaped'];reg=read(root/'registration.json');rear=root/role/'backend'/role;data=read(rear/'state_data/data.json');cfg=read(rear/'configuration.json')['residual_pair']
  records={i:torch.load(rear/'nominal'/(i+'.pt'),map_location='cpu',weights_only=False) for i in data['splits']['train']+data['splits']['validation']};attach_records(records,data,cfg['sensor_geometry'])
  models={'parent':load_residual(torch.load(reg['parent_backend'],map_location='cpu',weights_only=False),'cpu').requires_grad_(False).eval(),'matched_local':load_residual(torch.load(rear/'training/comparison_epoch_60.pt',map_location='cpu',weights_only=False),'cpu').requires_grad_(False).eval()}
  for identity,record in records.items():
   group='validation6' if identity in data['splits']['validation'] else 'new18' if identity in new_ids else 'old92';gate=measured_gate(record['sensor_geometry']);valid=record['supervision_mask'].bool();pred={}
   for variant,model in models.items():
    state=None;fields={k:[] for k in ['raw','u_pre','u_exec','execution_bounds']}
    with torch.no_grad():
     for start in range(0,len(valid),32):
      stop=min(start+32,len(valid));inputs=residual_batch([record],start,stop,'cpu')
      if variant=='parent':inputs.pop('sensor_geometry')
      raw,state=model(inputs,state);chain=model.compose_chain(record['base'][None,start:stop],raw,record['gate'][None,start:stop],record['limits'],previous=inputs['robot'][...,58:87])
      for key in fields:fields[key].append(chain[key][0])
    pred[variant]={k:torch.cat(v) for k,v in fields.items()}
   for region,mask in [('all',valid),('gate_positive',valid&(gate>0))]:
    n=int(mask.sum())
    if not n:continue
    p=pred['parent'];c=pred['matched_local'];span=(p['execution_bounds'][...,1]-p['execution_bounds'][...,0]).clamp_min(1e-6);teacher=record['target'];error=(p['u_exec']-teacher).abs()/span;overshoot=(p['u_pre']-p['u_exec']).abs()/span;correction=(c['raw']-p['raw']).abs()
    for part,sl in [('arm',slice(0,7)),('hand',slice(7,29))]:
     key=(role,group,region,part);values=pop.setdefault(key,{k:[] for k in ['parent_raw_abs','parent_overshoot_spans','learned_correction_abs','parent_error_spans']})
     for name,v in [('parent_raw_abs',p['raw'].abs()),('parent_overshoot_spans',overshoot),('learned_correction_abs',correction),('parent_error_spans',error)]:values[name].extend(v[mask,sl].flatten().tolist())
     v=overshoot[mask,sl];e=error[mask,sl];rows.append(dict(role=role,identity=identity,group=group,region=region,part=part,legal_ticks=n,joint_values=v.numel(),overshoot_gt_one_span=int((v>1).sum()),overshoot_gt_five_spans=int((v>5).sum()),overshoot_gt_one_with_error_gt_quarter_span=int(((v>1)&(e>.25)).sum())))
 summary=[]
 for key,values in pop.items():
  part=[x for x in rows if (x['role'],x['group'],x['region'],x['part'])==key];summary.append(dict(zip(['role','group','region','part'],key),**{name:stat(v) for name,v in values.items()},**{name:sum(x[name] for x in part) for name in ['legal_ticks','joint_values','overshoot_gt_one_span','overshoot_gt_five_spans','overshoot_gt_one_with_error_gt_quarter_span']}))
 assert not torch.cuda.is_initialized();result=dict(utc=time.time(),wall_s=time.time()-started,rows=rows,summary=summary,formal_updates=0,new_physics=0,final_test_opened=False,scope='Same recorded causal training/validation histories, each32tick frozen recurrent forward, repaired estimates, teacher labels only where actually legal. Proposal overshoot normalized by actual reachable span; measured conditional only, not online saturation or a causal failure diagnosis.')
 atomic_json(ROOT/'local_proposal_support_v1.json',result);print(json.dumps([x for x in summary if x['region']=='gate_positive']))
if __name__=='__main__':main()
