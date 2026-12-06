"""Actual-history validation of a staged fixed causal-history extension."""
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
m=module('visuotactile.staged_history_local_adapter',stage/'local_feedback_adapter.py');native=module('visuotactile.models.staged_history_native_dp',stage/'native_dp.py')
def equal(a,b):
 if isinstance(a,torch.Tensor):return torch.equal(a,b)
 return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
def core(state):return {k:v for k,v in state.items() if k!='local_geometry_history'}

began=time.time();torch.set_num_threads(2);rows=[]
for role in 'AB':
 root=ROOT/f'reinitialized_local_r04_{role}_e60_attempt03';reg=read(root/'registration.json');cfg=read(root/role/'backend'/role/'configuration.json')['residual_pair']
 parent=load_residual(torch.load(reg['parent_backend'],map_location='cpu',weights_only=False),'cpu').eval().requires_grad_(False)
 base=copy.deepcopy(parent);base.__class__=native.TargetResidual;sensor_install(base,cfg['sensor_geometry'])
 current=copy.deepcopy(base);torch.manual_seed(481);m.install(current,m.CENTER_PROFILE)
 historical=copy.deepcopy(base);torch.manual_seed(481);m.install(historical,m.HISTORY_PROFILE)
 assert torch.equal(current.local_feedback_adapter.net[0].weight,historical.local_feedback_adapter.net[0].weight[:,:197])
 assert not torch.count_nonzero(historical.local_feedback_adapter.net[0].weight[:,197:])
 for key,value in current.local_feedback_adapter.state_dict().items():
  if key!='net.0.weight':assert torch.equal(value,historical.local_feedback_adapter.state_dict()[key])
 for model in [current,historical]:model.eval()
 entry=next(x for x in read(ROOT/'sensor_geometry_reinitialize_r04_v1/complete.json')['episodes'] if x['identity']=='r04_A_291204100')
 with np.load(entry['cache']) as z:condition=torch.from_numpy(z['condition'].copy())
 record=torch.load(root/role/'backend'/role/'nominal/r04_A_291204100.pt',map_location='cpu',weights_only=False);record['sensor_geometry']=condition
 inputs=residual_batch([record],0,len(condition),'cpu');gate=m.measured_gate(condition,m.HISTORY_PROFILE)
 normalized=((inputs['sensor_geometry']-historical.sensor_geometry.mean)/historical.sensor_geometry.std).clamp(-10,10)
 context,history_state=historical.local_feedback_adapter.history_context(normalized,inputs['valid'])
 for j,lag in enumerate([1,6,12]):
  assert torch.equal(context[:,lag:,j*53:j*53+52],normalized[:,:-lag])
  assert not context[:,:lag,j*53:j*53+53].any() and context[:,lag:,j*53+52].all()
 with torch.no_grad():
  old,old_state=parent({k:v for k,v in inputs.items() if k!='sensor_geometry'});a,sa=current(inputs);b,sb=historical(inputs)
  assert torch.equal(old,a) and torch.equal(old,b) and equal(old_state,core(sb)) and equal(history_state,sb['local_geometry_history'])
  _,prefix=historical(inputs,state_only=True);assert equal(prefix,sb)
  # Make the new history path materially affect the disposable model.
  historical.local_feedback_adapter.net[0].weight[:,197:].fill_(.01)
  historical.local_feedback_adapter.net[-1].weight.fill_(.001)
  learned,after=historical(inputs);assert equal(after,sb) and torch.equal(learned[0,gate==0],old[0,gate==0])
  changed={k:copy.deepcopy(v) for k,v in inputs.items()};changed['sensor_geometry'][:,300:]+=1
  future,_=historical(changed);assert torch.equal(learned[:,:300],future[:,:300])
  # Complete chunks, one frame at a time, and padded inactive observations share fixed history.
  state=None;chunks=[]
  for tick in range(len(condition)):
   small=residual_batch([record],tick,tick+1,'cpu');raw,state=historical(small,state);chunks.append(raw)
  error=float((torch.cat(chunks,1)-learned).abs().max());assert error<1e-5 and equal(state['local_geometry_history'],after['local_geometry_history'])
  invalid=copy.deepcopy(inputs);invalid['valid'].zero_();_,held=historical(invalid,after,state_only=True);assert equal(held['local_geometry_history'],after['local_geometry_history'])
  other_identity='r04_A_291204101'
  other=torch.load(root/role/'backend'/role/'nominal'/(other_identity+'.pt'),map_location='cpu',weights_only=False)
  other_entry=next(x for x in read(ROOT/'sensor_geometry_reinitialize_r04_v1/complete.json')['episodes'] if x['identity']==other_identity)
  with np.load(other_entry['cache']) as z:other['sensor_geometry']=torch.from_numpy(z['condition'].copy())
  multi=residual_batch([record,other],0,len(condition),'cpu');multiple,multiple_state=historical(multi)
  single,single_state=historical(residual_batch([other],0,len(other['robot']),'cpu'))
  for key in ['geometry','valid']:
   assert torch.equal(multiple_state['local_geometry_history'][key][0:1],after['local_geometry_history'][key])
   assert torch.equal(multiple_state['local_geometry_history'][key][1:2],single_state['local_geometry_history'][key])
  lane_error=max(float((multiple[0:1]-learned).abs().max()),float((multiple[1:2,:len(other['robot'])]-single).abs().max()))
  assert lane_error<1e-5
 assert all(torch.equal(v,historical.state_dict()[k]) for k,v in parent.state_dict().items())
 rows.append(dict(role=role,frames=len(condition),common_initial_parameters_exact=True,history_input_shape=list(context.shape),actual_causal_lags_exact=True,initial_raw_and_inherited_state_exact=True,prefix_only_history_exact=True,future_intervention_causal=True,zero_gate_command_exact=True,fixed_history_parameter_independent=True,one_tick_vs_full_max_abs=error,padding_does_not_advance=True,inherited_parameters_exact=True,two_real_unequal_histories_state_exact=True,two_lane_raw_max_abs=lane_error))
assert not torch.cuda.is_initialized();atomic_json(stage/'cpu_checks.json',dict(passed=True,utc=time.time(),wall_s=time.time()-began,rows=rows,source_sha256={str(p):sha256(p) for p in stage.glob('*.py')},production_changed=False,policy_optimizer_updates=0,temporary_optimizer_updates=0,physics_episodes=0,final_test_opened=False,scope='Disposable weight perturbation and exact fixed-state checks only; real CUDA training gate, formal learning and full autonomy remain pending.'))
print(json.dumps(rows))
