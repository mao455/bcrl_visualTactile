"""Prepare and verify frozen-core, sensor-local rear learning."""
import argparse,json,time
from pathlib import Path
import torch
from tools.ab_next_stage import read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json

def configure(root,role):
 from visuotactile.local_feedback_adapter import PROFILE,validate
 reg=read(root/'registration.json');adapter=validate(reg.get('adapter',PROFILE))
 for dest in [root/role/'backend',root/role/'backend'/role]:
  for name in ['session.json','configuration.json']:
   p=dest/name;obj=read(p);v=obj['residual_pair']
   assert not v.get('sensor_geometry') and v['continuation_from']['sha256']==reg['parent_backend_sha256']
   v.update(sensor_geometry=reg['sensor'],local_feedback_adapter=adapter,
    selection='Fixed comparison_epoch_60.pt; train only local adapter, no validation selection')
   atomic_json(p,obj)
 atomic_json(root/'local_configuration_ready.json',dict(utc=time.time(),registration_sha256=sha256(root/'registration.json')))

def gate(root,role):
 from visuotactile.anchor_continue import residual_setup
 from visuotactile.native_data import residual_batch,visual_records,cache_residual_episode
 from visuotactile.models.native_dp import load_residual,load_policy
 from visuotactile.local_feedback_adapter import measured_gate
 from visuotactile.precision import state_fp32
 state_fp32();torch.set_num_threads(2)
 reg=read(root/'registration.json');rear=root/role/'backend'/role
 s,v,data,records,model,cfg,lease=residual_setup(rear)
 saved=torch.load(reg['parent_backend'],map_location='cpu',weights_only=False)
 assert sha256(reg['parent_backend'])==reg['parent_backend_sha256']
 identity=reg['actual_new_ids'][0];assert identity in data['splits']['train'];record=records[identity]
 original_record=torch.load(rear/'nominal'/(identity+'.pt'),map_location='cpu',weights_only=False)
 if v.get('recorded_shadow_supervision') is not None:
  assert record['shadow_supervision_mask'].any() and not (record['shadow_supervision_mask']&record['executed_supervision_mask']).any()
  assert torch.equal(record['target'][record['executed_supervision_mask']],original_record['target'][record['executed_supervision_mask']])
 if v.get('sensor_teacher_supervision') is not None:
  assert cfg['teacher_supervision']=='unexecuted_sensor_conditioned_teacher_on_original_executed_mask'
  assert torch.equal(record['sensor_teacher_supervision_mask'],original_record['supervision_mask'])
  assert torch.equal(record['executed_target_retained'],original_record['target'])
  mask=record['sensor_teacher_supervision_mask'];assert (record['target'][mask]!=original_record['target'][mask]).any()
  assert torch.equal(record['target'][~mask],original_record['target'][~mask])
 assert all(torch.equal(value.cpu(),model.state_dict()[key].cpu()) for key,value in saved['model'].items())
 assert all(p.requires_grad==name.startswith('local_feedback_adapter.') for name,p in model.named_parameters())
 with lease.block():
  parent=load_residual(saved,'cuda:0');parent.requires_grad_(False)
  inputs=residual_batch([record],0,len(record['robot']),'cuda:0')
  with torch.no_grad():
   original,state=parent({k:x for k,x in inputs.items() if k!='sensor_geometry'});raw,new_state=model(inputs)
  def equal(a,b):return torch.equal(a,b) if isinstance(a,torch.Tensor) else a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
  core_state=lambda x:{k:v for k,v in x.items() if k not in ('local_geometry_history','local_geometry_recurrent')}
  assert torch.equal(raw,original) and equal(state,core_state(new_state))
  observed_gate=measured_gate(inputs['sensor_geometry'],v['local_feedback_adapter']);assert (observed_gate>0).any() and (observed_gate==0).any()
  frozen={k:x.detach().clone() for k,x in model.state_dict().items() if not k.startswith('local_feedback_adapter.')}
  optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4,weight_decay=1e-4)
  mask=record['supervision_mask'].to('cuda:0')[None];limits=record['limits'].to('cuda:0')[None,None];updates=[]
  for step in range(4 if v['local_feedback_adapter'].get('recurrent_hidden') else 2):
   optimizer.zero_grad(set_to_none=True);raw,_=model(inputs)
   chain=model.compose_chain(record['base'].to('cuda:0')[None],raw,record['gate'].to('cuda:0')[None],limits,previous=inputs['robot'][...,58:87])
   loss=model.objective_components(chain['u_exec'],record['target'].to('cuda:0')[None],chain['delta'],mask,
    u_pre=chain['u_pre'],execution_bounds=chain['execution_bounds'])['total']
   assert torch.isfinite(loss);loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
   assert torch.isfinite(norm) and norm>0
   recurrent_gradient=float(model.local_feedback_adapter.recurrent.weight_hh.grad.norm()) if v['local_feedback_adapter'].get('recurrent_hidden') else None
   optimizer.step();updates.append(dict(update=step+1,loss=float(loss),gradient_norm=float(norm),recurrent_gradient_norm=recurrent_gradient))
  assert all(torch.equal(value,model.state_dict()[key]) for key,value in frozen.items())
  with torch.no_grad():
   updated,updated_state=model(inputs);assert torch.equal(updated[observed_gate==0],original[observed_gate==0]) and equal(core_state(new_state),core_state(updated_state))
   if not v['local_feedback_adapter'].get('recurrent_hidden'):assert equal(new_state,updated_state)
   history_gpu_checks=None
   if v['local_feedback_adapter'].get('history_lags') is not None or v['local_feedback_adapter'].get('recurrent_hidden') is not None:
    assert torch.count_nonzero(model.local_feedback_adapter.net[0].weight[:,197:])>0
    _,prefix_state=model(inputs,state_only=True);assert equal(prefix_state,updated_state)
    carried=None;predictions=[]
    for first in range(0,len(record['robot']),32):
     chunk=residual_batch([record],first,min(first+32,len(record['robot'])),'cuda:0')
     value,carried=model(chunk,carried);predictions.append(value)
    sequence=torch.cat(predictions,1)
    recurrent=v['local_feedback_adapter'].get('recurrent_hidden') is not None
    if recurrent:
     assert updates[-1]['recurrent_gradient_norm']>0
     assert not torch.equal(new_state['local_geometry_recurrent'],updated_state['local_geometry_recurrent'])
     assert torch.allclose(carried['local_geometry_recurrent'],updated_state['local_geometry_recurrent'],atol=1e-6,rtol=0)
     assert not v.get('frozen_local_history_reuse')
    else:assert equal(carried['local_geometry_history'],updated_state['local_geometry_history'])
    full_chain=model.compose_chain(record['base'].to('cuda:0')[None],updated,record['gate'].to('cuda:0')[None],limits,previous=inputs['robot'][...,58:87])
    chunk_chain=model.compose_chain(record['base'].to('cuda:0')[None],sequence,record['gate'].to('cuda:0')[None],limits,previous=inputs['robot'][...,58:87])
    command_error=float((full_chain['u_exec']-chunk_chain['u_exec']).abs().max());assert command_error<=2e-6
    history_gpu_checks=dict(extra_history_weights_learned=True,prefix_only_full_state_exact=True,
      chunk_history_exact=not recurrent,chunk_command_max_abs_rad=command_error,
      recurrent_state_max_abs=float((carried['local_geometry_recurrent']-updated_state['local_geometry_recurrent']).abs().max()) if recurrent else None,
      raw_chunk_max_abs=float((sequence-updated).abs().max()),state_does_not_depend_on_local_parameters=not recurrent,current_parameter_prefix_replay_required=recurrent)
  near_change=float((updated-original)[observed_gate>0].abs().max());assert near_change>0
 del parent,model,inputs,original,updated,frozen,optimizer
 import gc
 gc.collect();torch.cuda.empty_cache()
 with lease.block():
  payload=torch.load(v['bases'][role]['checkpoint'],map_location='cpu',weights_only=False)
  front=load_policy(payload,'cuda:0').requires_grad_(False).eval()
  actual_observed=visual_records(rear/'state_data',[identity],'G00',device='cpu')
 actual=cache_residual_episode(front,actual_observed[identity],data['entries'][identity],lease,
  cache_identity=record['cache_identity'],planning_cadence=v['planning_cadence'],transfer_mode='episode',scheduler_index_mode='host')
 errors={key:float((actual[key]-original_record[key]).abs().max()) for key in ['plans','base','visual','robot','target','previous_nominal']}
 assert max(errors.values())<=1e-5
 exact={key:torch.equal(actual[key],original_record[key]) for key in ['plan_cursor','plan_valid','previous_nominal_valid','supervision_mask','control_segment'] if key in record}
 assert all(exact.values())
 atomic_json(root/'local_feedback_gate.json',dict(passed=True,utc=time.time(),role=role,actual_new_identity=identity,
  frames=len(record['robot']),inherited_all_tensors_exact=True,inherited_parameters_frozen=True,initial_raw_and_inherited_state_exact=True,
  zero_gate_raw_and_inherited_recurrent_state_exact_after_updates=True,positive_gate_raw_max_change=near_change,
  temporary_updates=updates,formal_updates=0,no_gate_checkpoint_saved=True,serial_cache_errors=errors,serial_cache_exact=exact,
  history_gpu_checks=history_gpu_checks,
  recorded_suggestion_ticks=int(record.get('shadow_supervision_mask',torch.zeros_like(record['supervision_mask'])).sum()),
  sensor_teacher_unexecuted_ticks=int(record.get('sensor_teacher_supervision_mask',torch.zeros_like(record['supervision_mask'])).sum()),
  training_supervision_contract=cfg.get('teacher_supervision'),
  serial_cache_comparison='Original immutable nominal payload; explicit training-only suggestion overlay is separately checked'))
 print(json.dumps(dict(passed=True,role=role,identity=identity)))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['configure','gate']);p.add_argument('--root',type=Path,required=True);p.add_argument('--role',choices=['A','B'],required=True);a=p.parse_args()
 (configure if a.mode=='configure' else gate)(a.root,a.role)
