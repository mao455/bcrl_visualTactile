"""Same-device frozen-cache gate. Install/run only after active owners close."""
import json,time,sys,gc
from pathlib import Path
import torch
from tools.ab_next_stage import ROOT,read
from visuotactile.models.native_dp import load_policy
from visuotactile.native_data import visual_records,cache_residual_episode
from visuotactile.frontend_sensor import attach
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.state_resources import lease_for
from visuotactile.precision import state_fp32

def run(output):
 state_fp32();torch.set_num_threads(2);lease=lease_for(output);began=time.time();rows=[]
 registration=read(output/'registration.json')
 for role,k in [('A',6),('B',3)]:
  learning=ROOT/f'front_geometry_{role}_e60_attempt01'
  assert read(learning/'project_exit.json')['children_reaped']
  root=learning/role/'backend';dr=root/'state_data'
  assert read(root/'cache_complete.json')['complete']
  index=read(root/role/'nominal/index.json');data=read(dr/'data.json');identity=data['splits']['train'][0]
  front=learning/role/'training/milestone_epoch_60.pt'
  assert sha256(front)==index['base_sha256']==registration['frontend_sha256'][role]
  assert index['sampler']['seed']==7091
  with lease.block():
   model=load_policy(torch.load(front,map_location='cpu',weights_only=False),'cuda:0').requires_grad_(False).eval()
   records=visual_records(dr,[identity],'G00',device='cpu');attach(records,data,model.frontend_geometry_profile);record=records[identity]
   full=torch.load(root/role/'nominal'/(identity+'.pt'),map_location='cpu',weights_only=False)
   assert sha256(root/role/'nominal'/(identity+'.pt'))==index['episodes'][identity]['sha256']
   prefix=dict(record)
   for key in ['robot','time','command','expert_command','clean_sample','supervision_mask','control_segment','sensor_geometry']:
    if key in prefix:prefix[key]=prefix[key][:13]
  actual=cache_residual_episode(model,prefix,data['entries'][identity],lease,cache_identity=full['cache_identity'],
    transfer_mode='episode',scheduler_index_mode='host',planning_cadence=index['planning_cadence'])
  errors={key:float((actual[key]-full[key][:13]).abs().max()) for key in ['plans','base','visual','robot','target','previous_nominal']}
  exact={key:torch.equal(actual[key],full[key][:13]) for key in ['plan_cursor','plan_valid','previous_nominal_valid']}
  passed=all(exact.values()) and all(v<=registration['maximum_absolute_error'] for v in errors.values())
  rows.append(dict(role=role,H=model.horizon,K=k,identity=identity,frames=13,frontend_sha256=sha256(front),
   cache_sha256=index['episodes'][identity]['sha256'],maximum_absolute_error=errors,exact=exact,passed=passed,
   sampler_device='cuda:0',seed=7091,sampling_shape=[1,model.horizon,29]))
  del model,records,full,actual,record,prefix;gc.collect();torch.cuda.empty_cache()
 atomic_json(output/'result.json',dict(utc=time.time(),rows=rows,passed=all(x['passed'] for x in rows),
  physics_episodes=0,training_updates=0,cache_changed=False,wall_s=time.time()-began,
  comparison='Same CUDA device algorithm/seed/shape, actual complete13-observation history; no CPU/CUDA seed equivalence assumption'))
 assert all(x['passed'] for x in rows)
 print(json.dumps(rows))
if __name__=='__main__':run(Path(sys.argv[1]).resolve())
