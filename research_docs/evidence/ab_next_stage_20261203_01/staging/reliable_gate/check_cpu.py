"""Actual CPU history checks of the staged gate variant, no formal learning."""
import copy,importlib.util,json,time
from pathlib import Path
import numpy as np,torch
from tools.ab_next_stage import ROOT,read
from visuotactile.models.native_dp import load_residual
from visuotactile.native_data import residual_batch
from visuotactile.sensor_feedback import install as sensor_install
from visuotactile.local_feedback_adapter import install as original_install,CENTER_PROFILE as PROFILE
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
stage=Path(__file__).parent;spec=importlib.util.spec_from_file_location('visuotactile.center_gate_staged',stage/'local_feedback_adapter.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
torch.set_num_threads(2);began=time.time();rows=[]
def eq(a,b):
 if isinstance(a,torch.Tensor):return torch.equal(a,b)
 return a.keys()==b.keys() and all(eq(a[k],b[k]) for k in a)
for role in 'AB':
 root=ROOT/f'reinitialized_local_r04_{role}_e60_attempt03';reg=read(root/'registration.json');cfg=read(root/role/'backend'/role/'configuration.json')['residual_pair']
 payload=torch.load(reg['parent_backend'],map_location='cpu',weights_only=False);parent=load_residual(payload,'cpu').requires_grad_(False).eval()
 base=copy.deepcopy(parent);sensor_install(base,cfg['sensor_geometry'])
 original=copy.deepcopy(base);torch.manual_seed(481);original_install(original,PROFILE)
 refactor=copy.deepcopy(base);torch.manual_seed(481);m.install(refactor,m.CENTER_PROFILE)
 center=copy.deepcopy(base);torch.manual_seed(481);m.install(center,m.RELIABLE_PROFILE)
 assert eq(original.state_dict(),refactor.state_dict()) and eq(original.state_dict(),center.state_dict())
 for model in [original,refactor,center]:model.eval()
 entry=next(x for x in read(ROOT/'sensor_geometry_reinitialize_r04_v1/complete.json')['episodes'] if x['identity']=='r04_A_291204100')
 with np.load(entry['cache']) as z:condition=torch.from_numpy(z['condition'].copy())
 record=torch.load(root/role/'backend'/role/'nominal/r04_A_291204100.pt',map_location='cpu',weights_only=False);record['sensor_geometry']=condition
 inputs=residual_batch([record],0,len(condition),'cpu');gate_old=m.measured_gate(condition,m.CENTER_PROFILE);gate_new=m.measured_gate(condition,m.RELIABLE_PROFILE)
 assert (gate_new>0).sum()>(gate_old>0).sum() and not ((gate_old>0)&(gate_new==0)).any()
 with torch.no_grad():
  x,s=original(inputs);y,t=refactor(inputs);z,u=center(inputs);assert torch.equal(x,y) and torch.equal(x,z) and eq(s,t) and eq(s,u)
  for model in [original,refactor,center]:model.local_feedback_adapter.net[-1].bias.fill_(.05)
  x,s=original(inputs);y,t=refactor(inputs);z,u=center(inputs);assert torch.equal(x,y) and eq(s,t) and eq(s,u)
  assert torch.equal(z[0,gate_new==0],x[0,gate_new==0])
  assert (z[0,(gate_old==0)&(gate_new>0)]-x[0,(gate_old==0)&(gate_new>0)]).abs().max()>0
  chain=center.compose_chain(record['base'][None],z,record['gate'][None],record['limits'],previous=inputs['robot'][...,58:87]);bounds=chain['execution_bounds'];assert ((chain['u_exec']>=bounds[...,0]-1e-6)&(chain['u_exec']<=bounds[...,1]+1e-6)).all()
 assert all(torch.equal(v,center.state_dict()[k]) for k,v in payload['model'].items())
 rows.append(dict(role=role,frames=len(condition),old_positive=int((gate_old>0).sum()),reliable_positive=int((gate_new>0).sum()),default_refactor_exact=True,same_all_initial_tensors=True,initial_full_raw_and_memory_exact=True,zero_gate_raw_and_all_memory_exact=True,inherited_state_exact=True,execution_bounds_preserved=True))
# Reliability is applied after the geometric rule for both registered profiles.
g=torch.zeros(5,52);g[1,38:50]=torch.tensor([.07,0.,0.]*4);g[2,38:50]=torch.tensor([.08,0.,0.]*4);g[3,50]=1.;g[4,51]=5/60
assert torch.equal(m.measured_gate(g,m.RELIABLE_PROFILE),torch.tensor([1.,1.,1.,0.,0.]))
for changed in [dict(m.RELIABLE_PROFILE,uses_truth=True),dict(m.RELIABLE_PROFILE,inner_distance_m=.07),dict(m.RELIABLE_PROFILE,unknown=True)]:
 try:m.validate(changed)
 except ValueError:pass
 else:raise AssertionError('Unregistered gate contract admitted')
assert not torch.cuda.is_initialized()
atomic_json(stage/'cpu_checks.json',dict(passed=True,utc=time.time(),wall_s=time.time()-began,rows=rows,source_sha256={str(p):sha256(p) for p in [stage/'local_feedback_adapter.py',Path(__file__)]},production_changed=False,formal_updates=0,temporary_optimizer_updates=0,physics_episodes=0,final_states_opened=False,scope='Parameter bias perturbation is disposable; genuine formal CUDA gradient gate and autonomous evaluation remain required'))
print(json.dumps(rows))
