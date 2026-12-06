"""Load actual learned A/B tensors through staged continuation; CPU only."""
import copy,importlib.util,json,sys,time,gc
from pathlib import Path
import numpy as np,torch
from tools.ab_next_stage import ROOT,read
from visuotactile.models.native_dp import load_policy,load_residual,NativePolicy,TargetResidual
from visuotactile.anchor_continue import load_residual_continuation
from visuotactile.training_resources import atomic_json
from visuotactile.compact import sha256
stage=ROOT/'staging/geometry_continuation';path=stage/'visuotactile/sensor_continuation.py'
spec=importlib.util.spec_from_file_location('visuotactile.sensor_continuation',path);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
torch.set_num_threads(2);assert not torch.cuda.is_initialized();rows=[]
for role in 'AB':
 front_path=ROOT/f'front_geometry_{role}_e60_attempt01'/role/'training/milestone_epoch_60.pt'
 saved=torch.load(front_path,map_location='cpu',weights_only=False);cfg=saved['configuration']['frontend_sensor_geometry']
 model=NativePolicy(saved['group'],saved['contract']['horizon'],modality=saved['contract']['modality']);model.contract=saved['contract']
 for name,value in model.named_buffers():value.copy_(saved['ema'][name])
 receipt=m.initialize_front(model,saved,cfg,m.VERSION)
 assert all(torch.equal(v,saved['ema'][k]) for k,v in model.state_dict().items())
 # Learned branch outputs and actual DDIM predictions must survive continuation.
 reference=load_policy(saved);condition=torch.zeros(1,512);geometry=torch.from_numpy(np.load(Path(cfg['sensor']['cache_root'])/'normalization.npz')['mean'])[None]
 model.eval();reference.eval()
 with torch.no_grad():
  c1=condition+model.frontend_geometry(geometry);c2=condition+reference.frontend_geometry(geometry)
  assert torch.equal(c1,c2)
  g1=torch.Generator().manual_seed(7091);g2=torch.Generator().manual_seed(7091)
  assert torch.equal(model.predict(c1,g1,scheduler_index_mode='host'),reference.predict(c2,g2,scheduler_index_mode='host'))
  assert torch.equal(g1.get_state(),g2.get_state())
 del model,reference,saved;gc.collect()
 back_path=ROOT/f'dual_geometry_{role}_rear60_attempt01'/role/'training/comparison_epoch_60.pt';saved=torch.load(back_path,map_location='cpu',weights_only=False);cfg=saved['configuration'];state=saved['model']
 model=TargetResidual(state,state['scales'],execution_adapter=cfg['execution_adapter'],loss_contract=cfg['loss_contract'],history_contract=cfg['history_contract'],output_contract=cfg['output_contract'],horizon=saved['contract']['horizon'])
 back=m.install_rear(model,saved,cfg['sensor_geometry'],m.VERSION)
 audit=load_residual_continuation(model,saved,cfg['residual_statistics_sha256'],horizon_adaptation=cfg.get('horizon_adaptation'))
 assert all(torch.equal(v,state[k]) for k,v in model.state_dict().items())
 rejected=[]
 for label,version,newcfg in [('implicit',None,cfg['sensor_geometry']),('changed_affine',m.VERSION,dict(cfg['sensor_geometry'],normalization_clip=9.))]:
  candidate=TargetResidual(state,state['scales'],execution_adapter=cfg['execution_adapter'],loss_contract=cfg['loss_contract'],history_contract=cfg['history_contract'],output_contract=cfg['output_contract'],horizon=saved['contract']['horizon'])
  try:m.install_rear(candidate,saved,newcfg,version)
  except ValueError:rejected.append(label)
  else:raise AssertionError(label)
  del candidate
 rows.append(dict(role=role,frontend_sha256=sha256(front_path),backend_sha256=sha256(back_path),front=receipt,rear=back,exact_all_tensors=True,exact_frontend_ddim_and_rng=True,rejected=rejected))
 del model,saved;gc.collect()
assert not torch.cuda.is_initialized()
atomic_json(stage/'actual_cpu_gate.json',dict(passed=True,rows=rows,utc=time.time(),updates=0,physics_episodes=0,production_changed=False,
 implementation_sha256=sha256(path),scope='Actual learned tensors and complete CPU DDIM preservation; same-cache identity gate only, extended-cache and formal pipeline gate still required'))
print(json.dumps(dict(passed=True,roles=[x['role'] for x in rows])))
