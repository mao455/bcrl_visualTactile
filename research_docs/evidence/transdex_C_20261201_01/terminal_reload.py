"""Strict reload of C final pair and actual batch-controller recorded-history parity."""
import copy,json,time
from pathlib import Path
import h5py
import torch
from tools.transdex_c import RUN,read
from tools.tight_fresh_train import inputs
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.models.native_dp import load_policy,load_residual
from visuotactile.transdex_cache import cache_episode
from visuotactile.offline_planning import profile
from visuotactile.continuous_vision import encode_dense
from visuotactile.native_data import Episode,residual_batch
from visuotactile.gpu_batch_controller import MultiPolicyController
from tools.transdex_c_acceptance import Lease

def main():
 from visuotactile.precision import state_fp32
 state_fp32();torch.set_num_threads(2);root=RUN
 fp=root/'C/training/best.pt';bp=root/'C/backend/B/training/best.pt'
 f=torch.load(fp,map_location='cpu',weights_only=False);b=torch.load(bp,map_location='cpu',weights_only=False)
 assert f['epoch']==b['epoch']==60 and f['updates']==12360 and b['updates']==48720
 assert not f.get('disposable') and not b.get('disposable')
 assert b['configuration']['base_sha256']==sha256(fp)
 front=load_policy(f,'cuda').eval().requires_grad_(False);rear=load_residual(b,'cuda').eval().requires_grad_(False)
 dr,data,records,stats=inputs(root,'B');identity=data['splits']['train'][0];r=records[identity]
 binding=dict(base_checkpoint_sha256=sha256(fp),statistics_sha256=sha256(dr/'statistics.pt'),data_sha256=sha256(dr/'data.json'),residual_statistics_sha256=sha256(dr/'statistics.pt'))
 cached=cache_episode(front,r,data['entries'][identity],Lease(),progress=lambda **kw:None,cache_identity=binding,offline_planning_profile=profile(64),frozen_visual_io=read(root/'frozen_visual_io.json'))
 n=25;inp=residual_batch([cached],0,n,'cuda')
 with torch.no_grad():
  raw,_=rear(inp);chain=rear.compose_chain(cached['base'][None,:n].cuda(),raw,cached['gate'][None,:n].cuda(),cached['limits'].cuda()[None,None],previous=inp['robot'][...,58:87])
  conditions,anchors=encode_dense(front,r,episode=Episode(dr,identity,'I-HistoryDP'),stop=n)
 with h5py.File(data['entries'][identity]['path']) as stream:
  meta=json.loads(stream.attrs['metadata_json']);g=stream['episodes/'+data['entries'][identity]['episode']];packets=[]
  for t in range(n):
   packet={k:torch.from_numpy(v[t:t+1]) for k,v in g['obs'].items()}
   packet['image']=torch.cat((torch.from_numpy(g['frames/rgb_u8'][t:t+1]).float()/255,torch.from_numpy(g['frames/depth_m'][t:t+1])),2)
   packet['depth_m']=torch.from_numpy(g['frames/depth_m'][t:t+1]);packet['depth_valid']=torch.from_numpy(g['frames/depth_valid'][t:t+1]);packets.append(packet)
 # Replay the recorded expert history under the actual absolute policy interface.
 # Geometry, observed q, cameras and real two-substep measurements are unchanged.
 meta=copy.deepcopy(meta);meta['action_control_mode']='absolute_joint_position_target_rad';meta['control_dt']=1/60
 meta['config']['action']={k:rear.execution_adapter[k] for k in ('dof_speed_scale','arm_moving_average','hand_moving_average')}
 controllers=[]
 for _ in range(2):
  c=MultiPolicyController({'C':b},meta,None,1,neural_batch=True,scheduler_index_mode='host');c.assign(0,'C');c.models['C'].lanes[0].base.generator.manual_seed(7091);controllers.append(c)
 assert all(c.models['C'].policy_kind=='transdex_C' for c in controllers)
 errors=[];condition_errors=[];force_condition_errors=[];force_plan_errors=[];force_command_effect=[]
 with torch.no_grad():
  for t,packet in enumerate(packets):
   commands=[]
   for ordinal,c in enumerate(controllers):
    lane=c.models['C'].lanes[0]
    if t:
     row=r['robot'][t];stamp=packet['time_s'][0]-row[174].cpu();lane.base.position_previous=(row[116:145].cuda(),row[145:174].cuda(),stamp.cuda())
    observed=copy.deepcopy(packet)
    if ordinal:
     observed['contact_substeps_w_N']+=1.;observed['contact_substeps_local_N']-=.5
    command=c.act(observed,dict(joint_position_rad=r['robot'][t,:29][None],joint_velocity_rad_s=r['robot'][t,29:58][None]),[True]);commands.append(command.cuda())
   errors.append(float((commands[0]-chain['u_exec'][:,t]).abs().max()))
   force_command_effect.append(float((commands[0]-commands[1]).abs().max()))
   a,z=[c.models['C'].lanes[0].base for c in controllers]
   force_plan_errors.append(float((a.plan-z.plan).abs().max()))
   if t%12==0:
    condition_errors.append(float((a.last_condition-conditions[t//12:t//12+1]).abs().max()));force_condition_errors.append(float((a.last_condition-z.last_condition).abs().max()))
  c=controllers[0];lane=c.models['C'].lanes[0];lane.base.generator.manual_seed(7091);packet=copy.deepcopy(packets[0]);packet['episode_id']+=1
  reset=c.act(packet,dict(joint_position_rad=r['robot'][0,:29][None],joint_velocity_rad_s=r['robot'][0,29:58][None]),[True]);reset_error=float((reset.cuda()-chain['u_exec'][:,0]).abs().max())
 result=dict(passed=max(errors)<3e-5 and max(condition_errors)<3e-5 and reset_error<3e-5 and max(force_condition_errors)==0. and max(force_plan_errors)==0.,
  frontend=dict(path=str(fp.resolve()),sha256=sha256(fp),epoch=f['epoch'],updates=f['updates']),backend=dict(path=str(bp.resolve()),sha256=sha256(bp),epoch=b['epoch'],updates=b['updates']),
  identity=identity,frames=n,guard_override=False,disposable=False,actual_dispatch='MultiPolicyController -> CController -> original GPU native command composition',
  final_command_max_abs_rad=max(errors),condition_max_abs=max(condition_errors),reset_command_max_abs_rad=reset_error,
  force_perturb_G00_condition_max_abs=max(force_condition_errors),force_perturb_G00_plan_max_abs_rad=max(force_plan_errors),force_perturb_final_command_max_abs_rad=max(force_command_effect),
  vision_execution=c.models['C'].vision_execution_report(),scope='Teacher-forced real recorded history; controller/transport acceptance, not a new physical autonomous outcome',utc=time.time())
 atomic_json(root/'audit/terminal_reload.json',result);print(json.dumps(result),flush=True);assert result['passed'],result
if __name__=='__main__':main()
