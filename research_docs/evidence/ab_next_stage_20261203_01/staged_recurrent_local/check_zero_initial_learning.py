"""Verify no dead gradient path from exact zero initial recurrent readout columns."""
import importlib.util,time,json,copy
from pathlib import Path
import numpy as np,torch
from tools.ab_next_stage import ROOT,read
from visuotactile.models.native_dp import load_residual
from visuotactile.sensor_feedback import install
from visuotactile.native_data import residual_batch
from visuotactile.training_resources import atomic_json
stage=Path(__file__).parent
def module(name,p):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
m=module('visuotactile.staged_recurrent_local_adapter',stage/'local_feedback_adapter.py');native=module('visuotactile.models.staged_recurrent_native_dp',stage/'native_dp.py');torch.set_num_threads(2);rows=[];start=time.time()
for role in 'AB':
 root=ROOT/f'reinitialized_local_r04_{role}_e60_attempt03';reg=read(root/'registration.json');cfg=read(root/role/'backend'/role/'configuration.json')['residual_pair'];model=load_residual(torch.load(reg['parent_backend'],map_location='cpu',weights_only=False),'cpu').eval();model.__class__=native.TargetResidual;install(model,cfg['sensor_geometry']);m.install(model,m.RECURRENT_PROFILE)
 record=torch.load(root/role/'backend'/role/'nominal/r04_A_291204100.pt',map_location='cpu',weights_only=False);entry=next(x for x in read(ROOT/'sensor_geometry_reinitialize_r04_v1/complete.json')['episodes'] if x['identity']=='r04_A_291204100')
 with np.load(entry['cache']) as z:record['sensor_geometry']=torch.from_numpy(z['condition'].copy())
 x=residual_batch([record],0,len(record['robot']),'cpu');opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4,weight_decay=1e-4);gradients=[]
 for step in range(4):
  opt.zero_grad(set_to_none=True);raw,state=model(x);c=model.compose_chain(record['base'][None],raw,record['gate'][None],record['limits'][None,None],previous=x['robot'][...,58:87]);loss=model.objective_components(c['u_exec'],record['target'][None],c['delta'],record['supervision_mask'][None],u_pre=c['u_pre'],execution_bounds=c['execution_bounds'])['total'];loss.backward();gradients.append(dict(update=step+1,loss=float(loss),recurrent=float(model.local_feedback_adapter.recurrent.weight_hh.grad.norm()),new_columns=float(model.local_feedback_adapter.net[0].weight.grad[:,197:].norm())));torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
 assert gradients[-1]['recurrent']>0 and gradients[-1]['new_columns']>0;rows.append(dict(role=role,gradients=gradients))
assert not torch.cuda.is_initialized();atomic_json(stage/'zero_initial_learning_cpu.json',dict(passed=True,utc=time.time(),wall_s=time.time()-start,rows=rows,formal_updates=0,temporary_updates_per_role=4,production_changed=False,physics_episodes=0));print(json.dumps(rows))
