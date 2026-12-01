"""Disposable real-history transport and original-objective C acceptance."""
import copy,json,time
from contextlib import nullcontext
from pathlib import Path
import h5py
import torch
from tools.transdex_c import RUN,read
from tools.tight_fresh_train import inputs,new_model,fresh_objective
from visuotactile.training_resources import atomic_json
from visuotactile.checkpointing import save
from visuotactile.compact import sha256
from visuotactile.native_data import Episode,residual_batch
from visuotactile.models.native_dp import load_residual
from visuotactile.models.vendor.ema_model import EMAModel
from visuotactile.transdex_models import install_frontend,install_backend,copy_compatible

class Lease:
 def block(self):return nullcontext()
 def check(self):pass

def gradients(model,prefixes,before):
 result={}
 for prefix in prefixes:
  ps=[(n,p) for n,p in model.named_parameters() if n.startswith(prefix)]
  norm=sum(float(p.grad.double().square().sum()) for n,p in ps if p.grad is not None)**.5
  change=max(float((p.detach()-before[n]).abs().max()) for n,p in ps)
  assert norm>0 and change>0,(prefix,norm,change)
  result[prefix]=dict(gradient_norm=norm,max_parameter_change=change)
 return result

def frontend(root):
 from visuotactile.trajectory_training import execute_update
 from visuotactile.fresh_visit_sampling import load_profile,visit
 from visuotactile.recurrent_execution import validate
 from visuotactile.latest_takeover_sampling import sampling_plan,episode_deck
 dr,data,records,stats=inputs(root,'B');c=read(root/'C/continuation.json')
 model=install_frontend(new_model('B',stats));parent=torch.load(c['path'],map_location='cpu',weights_only=False)
 audit=copy_compatible(model,parent['ema'],encoder_prefix='vision.')
 model._offline_recurrent_execution=validate(read(root/'recurrent_execution.json'))
 objective,_,_=fresh_objective(root,'B',data,records)
 _,mult=sampling_plan(data,c['sampling_contract']);order=episode_deck(data['splits']['train'],mult,torch.Generator().manual_seed(2026111402));ids=order[:2]
 episodes=[Episode(dr,i,'I-HistoryDP',frozen_visual_io=read(root/'frozen_visual_io.json')) for i in ids]
 selections=[visit(records[i],load_profile(root),identity=i,epoch=1,visit_index=j+1) for j,i in enumerate(ids)]
 opt=torch.optim.AdamW(model.parameters(),lr=c['learning_rate'],betas=(.95,.999),weight_decay=1e-6)
 averaged=copy.deepcopy(model).eval().requires_grad_(False);ema=EMAModel(averaged,power=.75)
 before={n:p.detach().clone() for n,p in model.named_parameters() if n.startswith('vision.')}
 torch.cuda.reset_peak_memory_stats();began=time.perf_counter()
 result=execute_update(model,opt,ema,objective,ids,[records[i] for i in ids],episodes,
  torch.Generator(device='cuda').manual_seed(2026111403),selected_anchors=[v[0] for v in selections],
  anchor_receipts=[v[1] for v in selections],geometry_generators=[v[2] for v in selections],geometry_sampling_profile=load_profile(root)['geometry'])
 torch.cuda.synchronize()
 result.update(disposable=True,formal_updates=0,identities=ids,frames=[len(records[i]['time']) for i in ids],
  wall_s=time.perf_counter()-began,peak_cuda_bytes=torch.cuda.max_memory_allocated(),
  modules=gradients(model,['vision.point_encoder','vision.overall_point_encoder','vision.projection','vision.attention'],before),
  original_B_objective=True,scope='One original full B2 transaction; discarded, never used as formal initialization')
 atomic_json(root/'audit/full_B2_gate.json',result);print(json.dumps(result),flush=True)

def transport(root):
 from visuotactile.transdex_cache import cache_episode
 from visuotactile.offline_planning import profile
 from visuotactile.transdex_controller import CController
 from visuotactile.continuous_vision import encode_dense
 dr,data,records,stats=inputs(root,'B');c=read(root/'C/continuation.json');identity=data['splits']['train'][0];r=records[identity]
 front=install_frontend(new_model('B',stats));p=torch.load(c['path'],map_location='cpu',weights_only=False);copy_compatible(front,p['ema'],encoder_prefix='vision.')
 front.eval().requires_grad_(False)
 binding=dict(base_checkpoint_sha256='0'*64,statistics_sha256=sha256(dr/'statistics.pt'),data_sha256=sha256(dr/'data.json'),residual_statistics_sha256=sha256(dr/'statistics.pt'))
 cached=cache_episode(front,r,data['entries'][identity],Lease(),progress=lambda **kw:None,cache_identity=binding,offline_planning_profile=profile(64),frozen_visual_io=read(root/'frozen_visual_io.json'))
 n=25;inp=residual_batch([cached],0,n,'cuda')
 parent=torch.load(c['previous_backend'],map_location='cpu',weights_only=False);rear=install_backend(load_residual(parent,'cuda'));copy_compatible(rear,parent['model'],encoder_prefix='tactile.')
 rear.train();before={name:q.detach().clone() for name,q in rear.named_parameters() if name.startswith('tactile.')}
 opt=torch.optim.AdamW(rear.parameters(),lr=1e-4,weight_decay=1e-4);raw,_=rear(inp)
 limits=cached['limits'].cuda()[None,None];chain=rear.compose_chain(cached['base'][None,:n].cuda(),raw,cached['gate'][None,:n].cuda(),limits,previous=inp['robot'][...,58:87])
 legal=cached['supervision_mask'][None,:n].cuda() if 'supervision_mask' in cached else inp['valid']
 loss=rear.objective(chain['u_exec'],cached['target'][None,:n].cuda(),chain['delta'],legal,u_pre=chain['u_pre'],execution_bounds=chain['execution_bounds'])
 opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(rear.parameters(),1.);opt.step()
 grad=gradients(rear,['tactile.force_encoder','tactile.mini_pointnet','tactile.self_attention_blocks','tactile.cross_attention_blocks','tactile.projection','tactile.memory'],before)
 rear.eval().requires_grad_(False)
 with torch.no_grad():
  raw,_=rear(inp);alter=copy.deepcopy(inp);alter['tactile']['force_w_N']+=1;alter['tactile']['force_local_N']-=.5
  alt_raw,_=rear(alter);f0=rear.tactile(inp['tactile'],inp['tactile_valid']);f1=rear.tactile(alter['tactile'],alter['tactile_valid']);response=float((f1-f0).abs().max());assert response>0
  chain=rear.compose_chain(cached['base'][None,:n].cuda(),raw,cached['gate'][None,:n].cuda(),limits,previous=inp['robot'][...,58:87])
 # Saved disposable identity is confined to audit, never a formal checkpoint.
 audit=root/'audit/transport_disposable';audit.mkdir(exist_ok=True)
 fp=dict(p,model=front.state_dict(),ema=front.state_dict(),contract=front.contract,updates=1,continuation_updates=1,disposable=True)
 save(audit/'frontend.pt',fp)
 rp=dict(parent,model=rear.state_dict(),contract=front.contract,updates=1,continuation_updates=1,disposable=True,configuration=dict(parent['configuration'],base_checkpoint=str(audit/'frontend.pt'),base_sha256=sha256(audit/'frontend.pt'),perception_encoder='transdex_C_perception_v1'))
 save(audit/'backend.pt',rp)
 with h5py.File(data['entries'][identity]['path']) as stream:
  meta=json.loads(stream.attrs['metadata_json']);g=stream['episodes/'+data['entries'][identity]['episode']]
  packets=[]
  for t in range(n):
   packet={k:torch.from_numpy(v[t:t+1]) for k,v in g['obs'].items()}
   packet['image']=torch.cat((torch.from_numpy(g['frames/rgb_u8'][t:t+1]).float()/255,torch.from_numpy(g['frames/depth_m'][t:t+1])),2)
   packet['depth_m']=torch.from_numpy(g['frames/depth_m'][t:t+1]);packet['depth_valid']=torch.from_numpy(g['frames/depth_valid'][t:t+1]);packets.append(packet)
 # Transport-only test injects the disposable payload into the real executor.
 # Production trained/disposable guards stay unchanged.
 from unittest.mock import patch
 # The source is an expert native-command capture. The replayed policy submits
 # absolute commands using the same registered physical map, as in B evaluation.
 meta=copy.deepcopy(meta);meta['action_control_mode']='absolute_joint_position_target_rad';meta['control_dt']=1/60
 meta['config']['action']={k:rear.execution_adapter[k] for k in ('dof_speed_scale','arm_moving_average','hand_moving_average')}
 with patch('visuotactile.state_history.trained_continuation_updates',return_value=1):
  controller=CController(rp,meta,None,1,neural_batch=True,scheduler_index_mode='host')
 controller.lanes[0].base.generator.manual_seed(7091)
 errors=[];condition_errors=[];robot_errors=[]
 with torch.no_grad():
  conditions,anchors=encode_dense(front,r,episode=Episode(dr,identity,'I-HistoryDP'),stop=n)
  for t,packet in enumerate(packets):
   if t:
    row=r['robot'][t];stamp=packet['time_s'][0]-row[174].cpu();controller.lanes[0].base.position_previous=(row[116:145].cuda(),row[145:174].cuda(),stamp.cuda())
   q=r['robot'][t,:29][None];qd=r['robot'][t,29:58][None]
   command=controller.act(packet,dict(joint_position_rad=q,joint_velocity_rad_s=qd),[True])
   errors.append(float((command.cuda()-chain['u_exec'][:,t]).abs().max()))
   robot_errors.append(float((controller.lanes[0].base.last_robot-r['robot'][t]).abs().max()))
   if t%12==0:condition_errors.append(float((controller.lanes[0].base.last_condition-conditions[t//12:t//12+1]).abs().max()))
  # A true episode reset empties both memories; compare with a fresh controller.
  reset=copy.deepcopy(packets[0]);reset['episode_id']+=1
  controller.lanes[0].base.generator.manual_seed(7091)
  again=controller.act(reset,dict(joint_position_rad=r['robot'][0,:29][None],joint_velocity_rad_s=r['robot'][0,29:58][None]),[True])
  reset_error=float((again.cuda()-chain['u_exec'][:,0]).abs().max())
 result=dict(passed=max(errors)<3e-5 and max(condition_errors)<3e-5 and max(robot_errors)<3e-5 and reset_error<3e-5,
  disposable=True,formal_updates=0,identity=identity,frames=n,actual_native_C_batch_controller=True,disposable_constructor_guard_injection='Test only; production guards unchanged',
  point_sampling='same deterministic raster rank and FPS first0',final_command_max_abs_rad=max(errors),
  condition_max_abs=max(condition_errors),robot_input_max_abs=max(robot_errors),reset_command_max_abs_rad=reset_error,
  real_C_geometry=True,force_fusion_response=response,G00_force_path='No tactile field is accepted by point projection or G00; fixed vision/robot condition unchanged',
  original_B_action_loss=float(loss),gradient_updates=grad,cache_frames=len(cached['robot']),cache_identity=cached['cache_identity'],
  controller_report=controller.vision_execution_report())
 atomic_json(root/'audit/real_geometry_transport_gate.json',result);print(json.dumps(result),flush=True);assert result['passed'],result

if __name__=='__main__':
 import argparse
 a=argparse.ArgumentParser();a.add_argument('stage',choices=['frontend','transport']);a.add_argument('--root',type=Path,default=RUN);args=a.parse_args()
 from visuotactile.precision import state_fp32
 state_fp32();torch.set_num_threads(4)
 (frontend if args.stage=='frontend' else transport)(args.root)
