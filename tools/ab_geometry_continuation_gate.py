"""Actual learned-geometry continuation on a new full corrective history."""
import argparse,gc,json,time
from pathlib import Path
import torch
from tools.ab_next_stage import ROOT,read
from tools.tight_fresh_train import inputs,new_model
from visuotactile.frontend_sensor import load
from visuotactile.sensor_continuation import initialize_front,VERSION
from visuotactile.models.native_dp import load_policy
from visuotactile.native_data import Episode
from visuotactile.continuous_vision import encode_dense
from visuotactile.anchor_sampling import labels
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.state_resources import lease_for
from visuotactile.precision import state_fp32

def check(root,role):
 state_fp32();torch.set_num_threads(2);lease=lease_for(root);source=read(root/role/'continuation.json')
 assert sha256(source['path'])==source['sha256'] and source['sensor_geometry_continuation']==VERSION
 with lease.block():
  dr,data,records,stats=inputs(root,role);saved=torch.load(source['path'],map_location='cpu',weights_only=False)
  model=new_model(role,stats,horizon=saved['contract']['horizon'])
  receipt=initialize_front(model,saved,load(root),VERSION)
  parent=load_policy(saved,'cuda')
  new=read(ROOT/'correction_round02_attempt01/learning_data_attempt01/registration.json')['admission_receipts']
  identity=new[0 if role=='A' else min(1,len(new)-1)]['identity'];record=records[identity]
  episode=Episode(dr,identity,'I-HistoryDP');episode.record.update(robot=record['robot'],time=record['time'],sensor_geometry=record['sensor_geometry'])
  model.eval()
  with torch.no_grad():
   original,anchors=encode_dense(parent,record,episode=episode)
   inherited,actual=encode_dense(model,record,episode=episode)
   assert torch.equal(anchors,actual) and torch.equal(original,inherited)
   indices=torch.arange(min(2,len(actual)),device=actual.device)
   g1=torch.Generator(device='cuda').manual_seed(7091);g2=torch.Generator(device='cuda').manual_seed(7091)
   assert torch.equal(parent.predict(original[indices],g1,scheduler_index_mode='host'),model.predict(inherited[indices],g2,scheduler_index_mode='host'))
   assert torch.equal(g1.get_state(),g2.get_state())
  del parent,original,inherited;gc.collect();torch.cuda.empty_cache()
  target,valid=labels(record,anchors,model.horizon);assert valid.sum()>0
  optimizer=torch.optim.AdamW(model.parameters(),lr=3e-5,betas=(.95,.999),weight_decay=1e-6)
  noise=torch.Generator(device='cuda').manual_seed(2026120302);updates=[];model.train()
  for step in range(2):
   lease.check();optimizer.zero_grad(set_to_none=True)
   condition,current=encode_dense(model,record,episode=episode);assert torch.equal(anchors,current)
   loss=model.loss(condition,target,valid,noise);loss.backward()
   gradient=model.frontend_geometry.net[-1].weight.grad
   assert torch.isfinite(loss) and torch.isfinite(gradient).all() and gradient.abs().max()>0
   norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.);assert torch.isfinite(norm);optimizer.step()
   updates.append(dict(step=step+1,loss=float(loss),gradient_norm=float(norm),geometry_gradient_max=float(gradient.abs().max())))
  atomic_json(root/'geometry_continuation_gate.json',dict(passed=True,role=role,source_sha256=source['sha256'],
   continuation=receipt,identity=identity,full_history_frames=len(record['time']),legal_label_slots=int(valid.sum()),
   initial_complete_conditions_and_ddim_and_rng_exact=True,disposable_updates=updates,formal_updates=0,
   no_checkpoint_used_by_formal_training=True,utc=time.time()))
  atomic_json(root/'gate.json',dict(passed=True,scope='Actual learned tensor transfer, new full corrective history, unchanged conditions/DDIM/RNG and two disposable finite-gradient updates; formal trainer reloads parent',
   gate_sha256=sha256(root/'geometry_continuation_gate.json'),actual_disposable_updates=2,formal_updates=0))
 print(json.dumps(dict(passed=True,role=role,identity=identity)))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--role',choices=['A','B'],required=True);a=p.parse_args();check(a.root,a.role)
