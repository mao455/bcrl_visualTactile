"""Conditional executed-action endpoint calibration, no control modification."""
from pathlib import Path
from contextlib import nullcontext
import argparse,json,time
import numpy as np,torch
from tools.ab_next_stage import ROOT,read
from visuotactile.compact import sha256
from visuotactile.anchor_continue import residual_prediction
from visuotactile.models.native_dp import load_residual
from visuotactile.sensor_feedback import attach_records
from visuotactile.position_control import reachable_position_bounds
from visuotactile.local_feedback_adapter import measured_gate,CENTER_PROFILE
from visuotactile.training_resources import atomic_json
class CPU:
 def block(self):return nullcontext()
def main(candidate=False):
 torch.set_num_threads(2);started=time.time();rows=[]
 for role in 'AB':
  root=ROOT/f'sensor_suffix_weight01_local_{role}_e60_attempt01';rear=root/role/'backend'/role;reg=read(root/'registration.json');cfg=read(rear/'configuration.json')['residual_pair'];data=read(rear/'state_data/data.json');index=read(rear/'nominal/index.json');records={}
  ids=data['aggregation']['new_training_ids']+data['splits']['validation']
  for identity in ids:
   path=rear/'nominal'/(identity+'.pt');assert sha256(path)==index['episodes'][identity]['sha256'];records[identity]=torch.load(path,map_location='cpu',weights_only=False)
  attach_records(records,data,cfg['sensor_geometry'])
  checkpoint=rear/'training/comparison_epoch_60.pt' if candidate else ROOT/f'sensor_takeover01_local_{role}_e60_attempt01'/role/'backend'/role/'training/comparison_epoch_60.pt'
  model=load_residual(torch.load(checkpoint,map_location='cpu',weights_only=False),'cpu').requires_grad_(False)
  for identity,record in records.items():
   pred=residual_prediction(model,record,CPU());target=record['target'];bounds=reachable_position_bounds(record['robot'][:,58:87],record['limits'],model.execution_adapter);lower,upper=bounds[...,0],bounds[...,1];span=(upper-lower).clamp_min(1e-6)
   true=((target-lower)/span).clamp(0,1);guess=((pred-lower)/span).clamp(0,1);positive=measured_gate(record['sensor_geometry'],CENTER_PROFILE)>0;mask=record['supervision_mask']
   for region,valid in [('all',mask),('center_positive',mask&positive),('center_zero',mask&~positive)]:
    for part,sl in [('arm',slice(0,7)),('hand',slice(7,29))]:
     t=true[valid,sl];p=guess[valid,sl];s=span[valid,sl];endpoint=(t<=.001)|(t>=.999);moving=s>1e-5
     active=endpoint&moving;correct=(t>.5)==(p>.5);interior=(p>.05)&(p<.95)
     rows.append(dict(role=role,identity=identity,split='validation6' if identity in data['splits']['validation'] else 'new_actual_suffix7',region=region,part=part,joint_ticks=t.numel(),moving_joint_ticks=int(moving.sum()),teacher_endpoint_ticks=int(active.sum()),student_endpoint_ticks=int((((p<=.001)|(p>=.999))&moving).sum()),endpoint_sign_correct=int((active&correct).sum()),endpoint_student_interior=int((active&interior).sum()),endpoint_correct_but_interior=int((active&correct&interior).sum()),sum_endpoint_fraction_abs_error=float((p-t).abs()[active].sum()),all_fraction_squared_error=float(((p-t).square()*moving).sum())))
 summary=[]
 for key in sorted({tuple(r[k] for k in ['role','split','region','part']) for r in rows}):
  selected=[r for r in rows if tuple(r[k] for k in ['role','split','region','part'])==key];s={k:sum(r[k] for r in selected) for k in ['joint_ticks','moving_joint_ticks','teacher_endpoint_ticks','student_endpoint_ticks','endpoint_sign_correct','endpoint_student_interior','endpoint_correct_but_interior','sum_endpoint_fraction_abs_error','all_fraction_squared_error']}
  s.update(teacher_endpoint_fraction=s['teacher_endpoint_ticks']/max(s['moving_joint_ticks'],1),endpoint_sign_accuracy=s['endpoint_sign_correct']/max(s['teacher_endpoint_ticks'],1),endpoint_predicted_interior_fraction=s['endpoint_student_interior']/max(s['teacher_endpoint_ticks'],1),endpoint_mean_fraction_abs_error=s['sum_endpoint_fraction_abs_error']/max(s['teacher_endpoint_ticks'],1))
  summary.append(dict(zip(['role','split','region','part'],key),**s))
 assert not torch.cuda.is_initialized()
 atomic_json(ROOT/f'sensor_suffix_weight01_{"trained" if candidate else "unit125"}_endpoint_diagnostic.json',dict(complete=True,utc=time.time(),wall_s=time.time()-started,rows=rows,summary=summary,formal_updates=0,physics=0,scope='Actual processed target and conditional reachable interval from actual previous actuator target. Endpoint tolerance0.1%ofspan,interior5–95%,moving span>1e-5rad; conditional source histories,not autonomous causes or changed loss.'))
 print(json.dumps([r for r in summary if r['region']=='center_positive']))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--candidate',action='store_true');a=p.parse_args();main(a.candidate)
