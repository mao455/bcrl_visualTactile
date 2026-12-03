"""Frozen-front rear-only matched-update experiment and real CUDA admission."""
import argparse,json,time
from pathlib import Path
import torch
from tools.ab_next_stage import read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json

def configure(root,role):
 from visuotactile.bounded_extension import matched_update_profile
 cfgroot=root/role/'backend';reg=read(root/'registration.json')
 for dest in [cfgroot,cfgroot/role]:
  for name in ['session.json','configuration.json']:
   p=dest/name;obj=read(p);v=obj['residual_pair']
   assert not v.get('episode_sampling') and not v.get('paired_group_deck') and not v.get('effective_exposure')
   v.update(matched_update_stop=reg['matched_update_stop'],bounded_extension=matched_update_profile('backend',32),
    maximum_control_tick_epochs=32,minimum_control_tick_epochs=32,comparison_control_tick_epochs=[],
    selection='Registered common complete-group update boundary; deploy last.pt only')
   atomic_json(p,obj)
 atomic_json(root/'matched_configuration_ready.json',dict(utc=time.time(),registration_sha256=sha256(root/'registration.json')))

def gate(root,role):
 from visuotactile.anchor_continue import residual_setup,residual_prefix_state,residual_aux
 from visuotactile.native_data import residual_batch,residual_supervision_mask,residual_previous_targets
 from visuotactile.precision import state_fp32
 from visuotactile.offline_sensor_cache import resolve
 state_fp32();torch.set_num_threads(2)
 reg=read(root/'registration.json');rear=root/role/'backend'/role
 s,v,data,records,model,cfg,lease=residual_setup(rear)
 saved=torch.load(v['continuation_from']['path'],map_location='cpu',weights_only=False)
 assert sha256(v['continuation_from']['path'])==v['continuation_from']['sha256']==reg['parent_backend_sha256']
 assert all(torch.equal(value.cpu(),saved['model'][key].cpu()) for key,value in model.state_dict().items())
 assert v['bases'][role]['sha256']==reg['frozen_frontend_sha256'] and model.sensor_geometry_profile==reg['deployment_sensor']
 attachment,audit=resolve(v,v['sensor_geometry'])
 new=[i for i in data['splits']['train'] if i.startswith('r03_')]
 identity=new[0] if new else data['splits']['train'][0]
 record=records[identity]
 from visuotactile.models.native_dp import load_policy
 from visuotactile.native_data import visual_records,cache_residual_episode
 from visuotactile.frontend_sensor import attach
 from visuotactile.offline_sensor_cache import frontend
 with lease.block():
  front_payload=torch.load(v['bases'][role]['checkpoint'],map_location='cpu',weights_only=False)
  front_model=load_policy(front_payload,'cuda:0').requires_grad_(False).eval()
  assert all(torch.equal(value.cpu(),front_payload['ema'][key].cpu()) for key,value in front_model.state_dict().items())
  original_profile=front_model.frontend_geometry_profile
  profile,_=frontend(v,original_profile)
  observed=visual_records(rear/'state_data',[identity],'G00',device='cpu');attach(observed,data,profile)
 actual=cache_residual_episode(front_model,observed[identity],data['entries'][identity],lease,
  cache_identity=record['cache_identity'],planning_cadence=v['planning_cadence'],
  transfer_mode='episode',scheduler_index_mode='host')
 errors={key:float((actual[key]-record[key]).abs().max()) for key in ['plans','base','visual','robot','target','previous_nominal']}
 exact={key:torch.equal(actual[key],record[key]) for key in ['plan_cursor','plan_valid','previous_nominal_valid','supervision_mask','control_segment'] if key in record}
 assert max(errors.values())<=1e-5 and all(exact.values())
 assert front_model.frontend_geometry_profile==original_profile and all(x.grad is None for x in front_model.parameters())
 del front_model,front_payload,actual,observed
 import gc
 gc.collect();torch.cuda.empty_cache()
 valid=record['supervision_mask'].nonzero().flatten();assert len(valid)>0
 start=int(valid[0])//32*32;stop=min(start+32,len(record['robot']))
 device=next(model.parameters()).device;rows=[]
 optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
 for step in range(2):
  with lease.block():
   model.train();optimizer.zero_grad(set_to_none=True)
   prefix=[residual_batch([record],n,min(n+32,start),device) for n in range(0,start,32)]
   state=residual_prefix_state(model,prefix);inputs=residual_batch([record],start,stop,device)
   raw,_=model(inputs,state);mask=residual_supervision_mask([record],start,stop,device)&inputs['valid']
   bounds=record['limits'].to(device)[None,None]
   chain=model.compose_chain(residual_aux([record],start,stop,'base',device),raw,
    residual_aux([record],start,stop,'gate',device)&inputs['valid'],bounds,previous=residual_previous_targets(inputs,bounds))
   loss=model.objective_components(chain['u_exec'],residual_aux([record],start,stop,'target',device),
    chain['delta'],mask,u_pre=chain['u_pre'],execution_bounds=chain['execution_bounds'])['total']
   assert torch.isfinite(loss);loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
   assert torch.isfinite(norm) and norm>0;optimizer.step()
   rows.append(dict(update=step+1,loss=float(loss),gradient_norm=float(norm),valid_ticks=int(mask.sum())))
 assert sha256(v['bases'][role]['checkpoint'])==reg['frozen_frontend_sha256']
 atomic_json(root/'frozen_rear_gate.json',dict(passed=True,utc=time.time(),role=role,variant=reg['variant'],
  initial_all_rear_tensors_exact=True,frontend_checkpoint_unchanged=True,online_sensor_profile_unchanged=True,
  training_attachment=audit,frontend_tensor_and_profile_preserved=True,serial_frontend_cache_max_errors=errors,serial_frontend_cache_exact=exact,identity=identity,full_prefix_frames=start,disposable_updates=rows,formal_updates=0,
  no_gate_checkpoint_saved=True))
 print(json.dumps(dict(passed=True,role=role,variant=reg['variant'])))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['configure','gate']);p.add_argument('--root',type=Path,required=True);p.add_argument('--role',choices=['A','B'],required=True);a=p.parse_args()
 (configure if a.mode=='configure' else gate)(a.root,a.role)
