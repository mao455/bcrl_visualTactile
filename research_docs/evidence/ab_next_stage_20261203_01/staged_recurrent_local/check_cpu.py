"""Actual recorded histories validate staged learned recurrent local conditioning."""
import copy,importlib.util,json,time
from pathlib import Path
import numpy as np,torch
from tools.ab_next_stage import ROOT,read
from visuotactile.models.native_dp import load_residual
from visuotactile.native_data import residual_batch
from visuotactile.sensor_feedback import install as sensor_install
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
stage=Path(__file__).parent
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
m=module('visuotactile.staged_recurrent_local_adapter',stage/'local_feedback_adapter.py');native=module('visuotactile.models.staged_recurrent_native_dp',stage/'native_dp.py')
def equal(a,b):return torch.equal(a,b) if isinstance(a,torch.Tensor) else a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
def core(state):return {k:v for k,v in state.items() if k!='local_geometry_recurrent'}
began=time.time();torch.set_num_threads(2);rows=[]
for role in 'AB':
 root=ROOT/f'reinitialized_local_r04_{role}_e60_attempt03';reg=read(root/'registration.json');cfg=read(root/role/'backend'/role/'configuration.json')['residual_pair'];parent=load_residual(torch.load(reg['parent_backend'],map_location='cpu',weights_only=False),'cpu').eval().requires_grad_(False)
 base=copy.deepcopy(parent);base.__class__=native.TargetResidual;sensor_install(base,cfg['sensor_geometry']);current=copy.deepcopy(base);torch.manual_seed(481);m.install(current,m.CENTER_PROFILE);child=copy.deepcopy(base);torch.manual_seed(481);m.install(child,m.RECURRENT_PROFILE)
 for key,value in current.local_feedback_adapter.state_dict().items():
  other=child.local_feedback_adapter.state_dict()[key]
  assert torch.equal(value,other[:,:197] if key=='net.0.weight' else other)
 assert not torch.count_nonzero(child.local_feedback_adapter.net[0].weight[:,197:]);assert sum(p.requires_grad for p in child.parameters())==10
 recurrent=model_guard=module('visuotactile.staged_frozen_local_history',stage/'frozen_local_history.py')
 import visuotactile.local_feedback_adapter as deployed_adapter
 original_validate=deployed_adapter.validate
 try:
  deployed_adapter.validate=m.validate
  try:recurrent.configure(recurrent.PROFILE,child,{})
  except ValueError as error:assert 'requires current-parameter prefix replay' in str(error)
  else:raise AssertionError('Learned state incorrectly accepted for frozen reuse')
 finally:deployed_adapter.validate=original_validate
 geometry={x['identity']:x for x in read(ROOT/'sensor_geometry_reinitialize_r04_v1/complete.json')['episodes']};records=[]
 for identity in ['r04_A_291204100','r04_A_291204101']:
  record=torch.load(root/role/'backend'/role/'nominal'/(identity+'.pt'),map_location='cpu',weights_only=False);entry=geometry[identity];assert sha256(entry['cache'])==entry['cache_sha256']
  with np.load(entry['cache']) as z:record['sensor_geometry']=torch.from_numpy(z['condition'].copy())
  records.append(record)
 record=records[0];n=len(record['robot']);inputs=residual_batch([record],0,n,'cpu');gate=m.measured_gate(record['sensor_geometry'],m.RECURRENT_PROFILE);child.eval()
 with torch.no_grad():
  old,old_state=parent({k:v for k,v in inputs.items() if k!='sensor_geometry'});initial,initial_state=child(inputs);assert torch.equal(old,initial) and equal(core(initial_state),old_state)
  _,prefix=child(inputs,state_only=True);assert equal(prefix,initial_state)
  # Activate output/history columns on this disposable instance before testing recurrent gradient.
  child.local_feedback_adapter.net[0].weight[:,197:].fill_(.01);child.local_feedback_adapter.net[-1].weight.fill_(.001)
 frozen={key:v.clone() for key,v in child.state_dict().items() if not key.startswith('local_feedback_adapter.')};opt=torch.optim.AdamW([p for p in child.parameters() if p.requires_grad],lr=1e-4);updates=[]
 for step in range(2):
  opt.zero_grad(set_to_none=True);raw,state=child(inputs);chain=child.compose_chain(record['base'][None],raw,record['gate'][None],record['limits'][None,None],previous=inputs['robot'][...,58:87]);loss=child.objective_components(chain['u_exec'],record['target'][None],chain['delta'],record['supervision_mask'][None],u_pre=chain['u_pre'],execution_bounds=chain['execution_bounds'])['total'];loss.backward();grad=float(child.local_feedback_adapter.recurrent.weight_hh.grad.norm());assert grad>0;norm=torch.nn.utils.clip_grad_norm_(child.parameters(),1.);opt.step();updates.append(dict(step=step+1,loss=float(loss),recurrent_gradient_norm=grad))
 assert all(torch.equal(value,child.state_dict()[key]) for key,value in frozen.items())
 with torch.no_grad():
  raw,full=child(inputs);assert torch.equal(raw[0,gate==0],old[0,gate==0]) and equal(core(full),old_state);assert not torch.equal(full['local_geometry_recurrent'],initial_state['local_geometry_recurrent'])
  _,prefix=child(inputs,state_only=True);assert equal(prefix,full)
  changed=copy.deepcopy(inputs);changed['sensor_geometry'][:,300:]+=1;future,_=child(changed);assert torch.equal(raw[:,:300],future[:,:300])
  state=None;chunks=[]
  for tick in range(n):
   value,state=child(residual_batch([record],tick,tick+1,'cpu'),state);chunks.append(value)
  err=float((torch.cat(chunks,1)-raw).abs().max());herror=float((state['local_geometry_recurrent']-full['local_geometry_recurrent']).abs().max());assert err<1e-5 and herror<1e-5
  invalid=copy.deepcopy(inputs);invalid['valid'].zero_();_,held=child(invalid,full,state_only=True);assert equal(held,full)
  multi,mstate=child(residual_batch(records,0,n,'cpu'));single,sstate=child(residual_batch([records[1]],0,len(records[1]['robot']),'cpu'));lane_error=max(float((multi[0:1]-raw).abs().max()),float((multi[1:2,:len(records[1]['robot'])]-single).abs().max()));assert lane_error<1e-5
  assert torch.allclose(mstate['local_geometry_recurrent'][0:1],full['local_geometry_recurrent'],atol=1e-6,rtol=0) and torch.allclose(mstate['local_geometry_recurrent'][1:2],sstate['local_geometry_recurrent'],atol=1e-6,rtol=0)
 rows.append(dict(role=role,frames=n,common_initial_parameters_exact=True,new_columns_zero=True,trainable_parameter_tensors=10,temporary_updates=updates,all_inherited_parameters_and_core_state_exact=True,initial_raw_exact=True,far_raw_exact=True,future_intervention_causal=True,state_only_matches_complete_exact=True,learned_state_changes_with_updates=True,current_parameter_prefix_replay_required=True,one_tick_full_raw_max_abs=err,one_tick_full_recurrent_max_abs=herror,padding_full_state_exact=True,two_lane_raw_max_abs=lane_error))
assert not torch.cuda.is_initialized();atomic_json(stage/'cpu_checks.json',dict(passed=True,utc=time.time(),wall_s=time.time()-began,rows=rows,source_sha256={str(p):sha256(p) for p in stage.glob('*.py')},production_changed=False,policy_optimizer_updates=0,temporary_optimizer_updates_per_role=2,physics_episodes=0,final_test_opened=False,scope='Only staged actual-history CPU checks on disposable copies, not trained candidate or autonomous improvement. Mandatory current-parameter prefix replay; frozen-state reuse contract cannot apply.'))
print(json.dumps(rows))
