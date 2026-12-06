"""Verify the exact formal128tick window with four actual unequal-length histories."""
import argparse,copy,json,time,importlib.util
from pathlib import Path
from contextlib import nullcontext
import torch
from tools.ab_next_stage import ROOT,read
from visuotactile.anchor_continue import residual_aux,residual_prefix_state
from visuotactile.native_data import residual_batch,residual_supervision_mask,residual_previous_targets
from visuotactile.models.native_dp import load_residual
from visuotactile.sensor_feedback import attach_records
from visuotactile.residual_tick_window import ResidualTickWindow,TICK_WINDOW_CONTRACT
from visuotactile.training_resources import atomic_json
from visuotactile.precision import state_fp32
stage=Path(__file__).parent;spec=importlib.util.spec_from_file_location('visuotactile.frozen_local_history',stage/'visuotactile/frozen_local_history.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

def equal(a,b):
 if torch.is_tensor(a):return torch.equal(a,b)
 if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
 if isinstance(a,(tuple,list)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
 return type(a)==type(b) and a==b

def run(device,output):
 state_fp32();torch.set_num_threads(2);began=time.time();rows=[]
 lease=None
 if device.startswith('cuda'):
  from visuotactile.state_resources import lease_for
  lease=lease_for(output)
 for role in 'AB':
  base=ROOT/f'local_feedback_{role}_e60_attempt01'/role/'backend'/role;payload=torch.load(base/'training/comparison_epoch_60.pt',map_location='cpu',weights_only=False)
  nominal=ROOT/f'local_feedback_r04_{role}_e60_attempt01'/role/'backend'/role;data=read(nominal/'state_data/data.json');ids=['r04_A_291204100','r04_A_291204104','r04_B_291204103','r04_A_291204101'];assert set(ids)<=set(data['splits']['train'])
  records={i:torch.load(nominal/'nominal'/(i+'.pt'),map_location='cpu',weights_only=False) for i in ids};attach_records(records,data,read(nominal/'configuration.json')['residual_pair']['sensor_geometry']);selected=list(records.values());length=max(len(r['robot']) for r in selected)
  with lease.block() if lease else nullcontext():
   models={n:load_residual(copy.deepcopy(payload),device).train() for n in ['replay','carry']}
   for m in models.values():assert module.configure(module.PROFILE,m,{})
   optimizers={n:torch.optim.AdamW(m.parameters(),lr=1e-4,weight_decay=1e-4) for n,m in models.items()}
  windows={n:ResidualTickWindow(TICK_WINDOW_CONTRACT) for n in models};states={n:None for n in models};dirty={n:False for n in models};prefix=[];seconds={n:0. for n in models};updates=[]
  for start in range(0,length,32):
   stop=min(start+32,length)
   with lease.block() if lease else nullcontext():
    inputs=residual_batch(selected,start,stop,device);mask=residual_supervision_mask(selected,start,stop,device)&inputs['valid'];results={};reports={}
    for n,m in models.items():
     if device.startswith('cuda'):torch.cuda.synchronize()
     t=time.perf_counter()
     if n=='replay' and mask.any() and dirty[n]:states[n]=residual_prefix_state(m,prefix);dirty[n]=False
     raw,states[n]=m(inputs,states[n]);limits=torch.stack([r['limits'] for r in selected]).to(device)[:,None];gate=residual_aux(selected,start,stop,'gate',device)&inputs['valid']
     chain=m.compose_chain(residual_aux(selected,start,stop,'base',device),raw,gate,limits,previous=residual_previous_targets(inputs,limits));parts=m.objective_components(chain['u_exec'],residual_aux(selected,start,stop,'target',device),chain['delta'],mask,u_pre=chain['u_pre'],execution_bounds=chain['execution_bounds']);loss=parts['total'];assert torch.isfinite(loss)
     if mask.any():windows[n].backward(loss,optimizers[n],weight_mass=float(mask.sum()),supervised_ticks=int(mask.sum()),contact_ticks=int((gate&mask).sum()),history_ticks=int(inputs['valid'].sum()),weight_report=dict(loss_components={k:float(v.detach()) for k,v in parts.items() if k!='total'}))
     if windows[n].pending and (windows[n].ready or stop==length):reports[n]=windows[n].step(m,optimizers[n]);dirty[n]=True
     def detach(v):return {k:detach(x) for k,x in v.items()} if isinstance(v,dict) else v.detach()
     states[n]=detach(states[n]);results[n]=(raw.detach(),chain['u_exec'].detach(),loss.detach())
     if device.startswith('cuda'):torch.cuda.synchronize()
     seconds[n]+=time.perf_counter()-t
    assert equal(results['replay'],results['carry']),(role,start,'commands_loss')
    assert equal(states['replay'],states['carry']),(role,start,'states')
    assert equal(models['replay'].state_dict(),models['carry'].state_dict()),(role,start,'model')
    assert equal(optimizers['replay'].state_dict(),optimizers['carry'].state_dict()),(role,start,'optimizer')
    if reports:assert equal(reports['replay'],reports['carry']);updates.append(reports['carry'])
    prefix.append(inputs)
  assert all(not w.pending for w in windows.values())
  rows.append(dict(role=role,identities=ids,frames=sum(len(r['robot']) for r in selected),temporary_updates=len(updates),supervised_ticks=sum(u['supervised_ticks'] for u in updates),exact_commands_losses_states_parameters_optimizers_reports=True,seconds=seconds,speedup=seconds['replay']/seconds['carry']))
  del models,optimizers,m,inputs,raw,states,chain,loss,parts,prefix,results,records,selected
  import gc
  gc.collect()
  if device.startswith('cuda'):torch.cuda.empty_cache()
 if device=='cpu':assert not torch.cuda.is_initialized()
 atomic_json(output/'result.json',dict(passed=True,device=device,utc=time.time(),rows=rows,wall_s=time.time()-began,production_changed=False,formal_updates=0,new_physics=0,scope='Actual4-history complete groups, unchanged formal128-supervised-tick gradient measure and AdamW; temporary learning discarded; local kernel timing excludes cache/data/validation'))
 print(json.dumps(rows))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--device',choices=['cpu','cuda:0'],required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(exist_ok=True);run(a.device,a.output)
