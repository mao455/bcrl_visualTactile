"""Staged-only real inherited model/record gate, no production mutation."""
import copy,gc,importlib.util,json,sys,time
from pathlib import Path
import numpy as np,torch
from tools.ab_next_stage import ROOT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.models.native_dp import load_residual
from visuotactile.sensor_feedback import profile,install as install_sensor
from visuotactile.native_data import residual_batch
STAGE=ROOT/'staging/local_feedback'
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
local=module('visuotactile.local_feedback_adapter',STAGE/'visuotactile/local_feedback_adapter.py')
staged=module('visuotactile.models.staged_local_dp',STAGE/'visuotactile/models/native_dp.py')
torch.set_num_threads(2);assert not torch.cuda.is_initialized();rows=[]
sensor=profile(ROOT/'sensor_geometry_cache_r03_v1');sources=read(ROOT/'correction_selection.json')
cache={r['identity']:r for r in read(ROOT/'sensor_geometry_cache_r03_v1/complete.json')['episodes']}
for role in 'AB':
 path=Path(sources[role]['backend']);saved=torch.load(path,map_location='cpu',weights_only=False)
 assert sha256(path)==sources[role]['backend_sha256'] and 'sensor_geometry' not in saved['configuration']
 rear=path.parent.parent;data=read(rear/'state_data/data.json')
 identity=data['splits']['train'][0];record=torch.load(rear/'nominal'/(identity+'.pt'),map_location='cpu',weights_only=False)
 c=cache[identity];assert data['entries'][identity]['source_sha256']==c['source_sha256'] and sha256(c['cache'])==c['cache_sha256']
 with np.load(c['cache']) as value:record['sensor_geometry']=torch.from_numpy(value['condition'].copy())
 inputs=residual_batch([record],0,len(record['robot']),'cpu');old_inputs={k:v for k,v in inputs.items() if k!='sensor_geometry'}
 original=load_residual(saved,'cpu');candidate=staged.load_residual(saved,'cpu')
 candidate=install_sensor(candidate,sensor);candidate=local.install(candidate,local.PROFILE)
 assert all(p.requires_grad==name.startswith('local_feedback_adapter.') for name,p in candidate.named_parameters())
 inherited={k:v.clone() for k,v in candidate.state_dict().items() if not k.startswith('local_feedback_adapter.')}
 def equal(a,b):
  return torch.equal(a,b) if isinstance(a,torch.Tensor) else a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
 with torch.no_grad():
  old,old_state=original(old_inputs);new,new_state=candidate(inputs)
  assert torch.equal(old,new) and equal(old_state,new_state)
 gate=local.measured_gate(inputs['sensor_geometry']);assert (gate>0).any() and (gate==0).any()
 optimizer=torch.optim.AdamW([p for p in candidate.parameters() if p.requires_grad],lr=1e-4)
 losses=[];mask=record['supervision_mask'][None];bounds=record['limits'][None,None]
 for step in range(2):
  optimizer.zero_grad(set_to_none=True);raw,_=candidate(inputs)
  chain=candidate.compose_chain(record['base'][None],raw,record['gate'][None],bounds,previous=inputs['robot'][...,58:87])
  loss=candidate.objective_components(chain['u_exec'],record['target'][None],chain['delta'],mask,
   u_pre=chain['u_pre'],execution_bounds=chain['execution_bounds'])['total']
  assert torch.isfinite(loss);loss.backward();norm=torch.nn.utils.clip_grad_norm_(candidate.parameters(),1.)
  assert torch.isfinite(norm) and norm>0;optimizer.step();losses.append(float(loss))
 assert all(torch.equal(v,candidate.state_dict()[k]) for k,v in inherited.items())
 with torch.no_grad():
  updated,updated_state=candidate(inputs);assert torch.equal(updated[gate==0],old[gate==0]);assert equal(updated_state,old_state)
  near_change=float((updated-old)[gate>0].abs().max());assert near_change>0
  changed=copy.deepcopy(inputs);cut=len(record['robot'])//2;changed['sensor_geometry'][:,cut:]+=1.
  future,_=candidate(changed);assert torch.equal(future[:,:cut],updated[:,:cut])
 payload=dict(saved,updates=2,model=candidate.state_dict(),configuration=dict(saved['configuration'],
  sensor_geometry=sensor,sensor_geometry_initialization=dict(requires_training_before_deployment=True),
  local_feedback_adapter=local.PROFILE,local_adapter_initialization=dict(requires_training_before_deployment=True)))
 restored=staged.load_residual(payload,'cpu')
 with torch.no_grad():assert torch.equal(restored(inputs)[0],updated)
 broken=copy.deepcopy(payload);broken['model']['sensor_geometry.net.2.bias'][0]=1.
 try:staged.load_residual(broken,'cpu');raise AssertionError('Accepted changed zero embedding')
 except ValueError:pass
 broken=copy.deepcopy(payload);broken['updates']=0
 try:staged.load_residual(broken,'cpu');raise AssertionError('Accepted untrained adapter')
 except ValueError:pass
 probe=torch.zeros(5,52);probe[1,38]=.07;probe[2,38]=.09;probe[3,50]=1;probe[4,51]=5/60
 assert torch.allclose(local.measured_gate(probe),torch.tensor([1.,.5,0.,0.,0.]),atol=1e-6)
 rows.append(dict(role=role,identity=identity,frames=len(record['robot']),H=candidate.horizon,
  inherited_checkpoint_sha256=sha256(path),initial_raw_and_state_exact=True,all_inherited_tensors_frozen_exact=True,checkpoint_roundtrip_exact=True,invalid_checkpoint_rejected=True,
  gate_zero_raw_exact_after_updates=True,causal_future_intervention_passed=True,near_raw_max_change=near_change,
  gate_positive_ticks=int((gate>0).sum()),legal_gate_positive_ticks=int(((gate>0)&mask).sum()),
  disposable_updates=2,losses=losses,formal_updates=0,no_checkpoint_saved=True))
 del candidate,original,saved,record;gc.collect()
atomic_json(STAGE/'cpu_gate.json',dict(passed=True,utc=time.time(),rows=rows,cpu_only=True,production_modified=False,
 source_sha256={str(p):sha256(p) for p in (STAGE/'visuotactile').rglob('*.py')}))
print(json.dumps(rows))
