"""Actual CPU control-learning equivalence of carrying frozen recurrent state across head updates."""
import copy,json,time
import torch
from tools.ab_next_stage import ROOT,read
from visuotactile.anchor_continue import residual_aux,residual_prefix_state
from visuotactile.native_data import residual_batch,residual_supervision_mask,residual_previous_targets
from visuotactile.models.native_dp import load_residual
from visuotactile.sensor_feedback import attach_records
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from tools.tight_fresh_forensics_gate import freeze,compare

def main():
 torch.set_num_threads(2);began=time.time();rows=[]
 for role in 'AB':
  base=ROOT/f'local_feedback_{role}_e60_attempt01'/role/'backend'/role;payload=torch.load(base/'training/comparison_epoch_60.pt',map_location='cpu',weights_only=False)
  nominal=ROOT/f'local_feedback_r04_{role}_e60_attempt01'/role/'backend'/role
  data=read(nominal/'state_data/data.json');identity='r04_B_291204103';record=torch.load(nominal/'nominal'/(identity+'.pt'),map_location='cpu',weights_only=False)
  config=read(nominal/'configuration.json')['residual_pair']['sensor_geometry'];attach_records({identity:record},data,config)
  models={name:load_residual(copy.deepcopy(payload),'cpu').train() for name in ['replay','carry']}
  for model in models.values():assert all(p.requires_grad==name.startswith('local_feedback_adapter.') for name,p in model.named_parameters())
  optimizers={name:torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4,weight_decay=1e-4) for name,model in models.items()}
  states={name:None for name in models};prefix=[];seconds={name:0. for name in models};steps=0
  for start in range(0,len(record['robot']),32):
   stop=min(start+32,len(record['robot']));inputs=residual_batch([record],start,stop,'cpu');mask=residual_supervision_mask([record],start,stop,'cpu')&inputs['valid'];results={}
   for name,model in models.items():
    t=time.perf_counter()
    if name=='replay' and mask.any():states[name]=residual_prefix_state(model,prefix)
    raw,states[name]=model(inputs,states[name]);limits=record['limits'][None,None];previous=residual_previous_targets(inputs,limits)
    chain=model.compose_chain(residual_aux([record],start,stop,'base','cpu'),raw,residual_aux([record],start,stop,'gate','cpu')&inputs['valid'],limits,previous=previous)
    loss=model.objective_components(chain['u_exec'],residual_aux([record],start,stop,'target','cpu'),chain['delta'],mask,u_pre=chain['u_pre'],execution_bounds=chain['execution_bounds'])['total']
    if mask.any():
     opt=optimizers[name];opt.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.);assert torch.isfinite(loss) and torch.isfinite(norm);opt.step()
    def detach(v):return {k:detach(x) for k,x in v.items()} if isinstance(v,dict) else v.detach()
    states[name]=detach(states[name]);results[name]=(raw.detach(),chain['u_exec'].detach(),loss.detach());seconds[name]+=time.perf_counter()-t
   assert all(torch.equal(a,b) for a,b in zip(results['replay'],results['carry'])),(role,start,'output')
   assert compare('states',freeze(states['replay']),freeze(states['carry']))['bitwise_equal'],(role,start,'state')
   assert all(torch.equal(v,models['carry'].state_dict()[k]) for k,v in models['replay'].state_dict().items()),(role,start,'weights')
   def equal(a,b):
    if torch.is_tensor(a):return torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return type(a)==type(b) and a==b
   assert equal(optimizers['replay'].state_dict(),optimizers['carry'].state_dict())
   steps+=int(mask.any());prefix.append(inputs)
  rows.append(dict(role=role,identity=identity,frames=len(record['robot']),temporary_updates_per_arm=steps,commands_raw_loss_states_parameters_optimizer_exact=True,wall_seconds=seconds,speedup=seconds['replay']/seconds['carry']))
 assert not torch.cuda.is_initialized()
 atomic_json(ROOT/'frozen_local_history_cpu_gate.json',dict(passed=True,utc=time.time(),wall_s=time.time()-began,rows=rows,production_changed=False,formal_training_updates=0,new_physics=0,prior_diagnostic_failure='First optimizer comparison helper rejected integer dictionary keys; original script/log retained, no formal learning or physical episode',scope='One complete actual new510-frame training history per role; temporary identical local-only updates after every supervised chunk, excluded from formal age; GPU and formal128tick-window verification still required'))
 print(json.dumps(rows))
if __name__=='__main__':main()
