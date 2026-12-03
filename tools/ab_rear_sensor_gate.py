"""Staged complete GPU controller check for rear-only estimator reacquisition."""
import argparse,copy,gc,json,sys,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np,torch
from tools.ab_next_stage import ROOT,read
from tools.tight_fresh_forensics_gate import load_source,controller_state,compare
from visuotactile.gpu_batch_controller import GPUBatchedResidualController
from visuotactile.models.native_vision import NativeDinoSpatial
from visuotactile.rear_sensor_runtime import VERSION,install_controller
from visuotactile.state_resources import lease_for
from visuotactile.precision import state_fp32
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json

def run(output):
 state_fp32();torch.set_num_threads(2);lease=lease_for(output);reg=read(output/'registration.json');rows=[]
 for source,digest in reg['source_sha256'].items():assert sha256(source)==digest,source
 for role,k in [('A',6),('B',3)]:
  binding=reg['models'][role];path=Path(binding['backend']);assert sha256(path)==binding['backend_sha256']
  saved=torch.load(path,map_location='cpu',weights_only=False);assert sha256(reg['source_data'][role])==reg['source_data_sha256'][role];data=read(reg['source_data'][role]);ids=reg.get('identities',['r04_A_291204100','r04_A_291204104']);ticks=reg.get('ticks',236)
  assert len(ids)==2 and 236<=ticks<=595
  assert set(ids)<=set(data['splits']['train'])
  loaded=[load_source(data['entries'][i],i,ticks) for i in ids]
  expected_root=Path(reg.get('expected_cache_root',str(ROOT/'r04_sensor_reinitialize_pilot01')))
  if 'expected_cache_completion_sha256' in reg:
   assert sha256(expected_root/'complete.json')==reg['expected_cache_completion_sha256']
   index={x['identity']:x for x in read(expected_root/'complete.json')['episodes']}
   for identity in ids:assert sha256(index[identity]['cache'])==index[identity]['cache_sha256']
  expected=[np.load(expected_root/(i+'.npz'))['condition'][:ticks].copy() for i in ids]
  metadata=copy.deepcopy(loaded[0][0]);metadata['joint_limits_rad']=[x[0]['joint_limits_rad'][0] for x in loaded]
  for view in range(3):
   for key in ['pos_env','quat_ros_wxyz','intrinsics']:metadata['cameras'][view][key]=[copy.deepcopy(x[0]['cameras'][view][key][0]) for x in loaded]
  metadata['execution_adapter']=saved['configuration']['execution_adapter']
  gate=ROOT/'staging/rear_reinit/cpu_gate.json'
  config=dict(version=VERSION,frontend_sha256=saved['configuration']['base_sha256'],extension=reg['extension'],gate=str(gate),gate_sha256=sha256(gate))
  with lease.block():
   dino=NativeDinoSpatial().cuda().eval();controllers={}
   for name in ['original','variant','repeat']:
    c=GPUBatchedResidualController(saved,metadata,dino,2,neural_batch=True,scheduler_index_mode='host',vision_microbatch=2,planning_stride=k)
    if name!='original':install_controller(SimpleNamespace(models={role:c}),{role:saved},{role:config})
    controllers[name]=c
  changes=[];elapsed={name:[] for name in controllers}
  for tick in range(ticks):
   samples=[x[1][tick] for x in loaded];packet={key:torch.cat([s[0][key] for s in samples]) for key in samples[0][0]}
   packet['depth_m']=packet['image'][:,:,3:4].clone();diagnostic={key:torch.cat([s[1][key] for s in samples]) for key in samples[0][1]};target=torch.cat([s[2] for s in samples]);commands={}
   with lease.block():
    for name,c in controllers.items():
     torch.cuda.synchronize();began=time.perf_counter();commands[name]=c.act(packet,diagnostic,[True,True]);torch.cuda.synchronize();elapsed[name].append(time.perf_counter()-began)
    assert torch.equal(commands['variant'],commands['repeat']) and torch.isfinite(commands['variant']).all()
    checks=[compare('complete_controller',controller_state(a),controller_state(b)) for a,b in zip(controllers['variant'].lanes,controllers['repeat'].lanes)]
    assert all(x['bitwise_equal'] for x in checks)
    assert torch.equal(commands['original'][1],commands['variant'][1]),('unchanged control lane',role,tick)
    assert compare('unchanged_control_state',controller_state(controllers['original'].lanes[1]),controller_state(controllers['variant'].lanes[1]))['bitwise_equal']
    if tick<210:assert torch.equal(commands['original'],commands['variant']),(role,tick)
    changes.append(float((commands['original'][0]-commands['variant'][0]).abs().max()))
    for name in ['variant','repeat']:
     for lane,lane_model in enumerate(controllers[name].lanes):
      observed=np.asarray(lane_model.sensor_geometry.records[-1]['condition'],dtype=np.float32);assert np.array_equal(observed,expected[lane][tick]),(role,lane,tick)
    for c in controllers.values():
     for lane in range(2):c.lanes[lane].base.command=target[lane:lane+1].to(c.device).clone()
     c.observe_execution(dict(position_requested_rad=target,position_applied_rad=target,episode_id=packet['episode_id'],step_id=packet['step_id']),[True,True])
   atomic_json(output/'progress.json',dict(role=role,tick=tick))
  reacquire=controllers['variant'].lanes[0].sensor_geometry.tracker.reinitializations;assert any(x['accepted'] for x in reacquire)
  if reg.get('require_changed_executed_command'):assert max(changes)>0,(role,'Reinitialized condition never changed an applied command')
  rows.append(dict(role=role,ticks=ticks,lanes=2,backend_sha256=sha256(path),conditions_match_offline=True,repeated_commands_and_state_exact=True,unchanged_control_lane_exact=True,before_trigger_exact=True,maximum_changed_lane_command_delta=max(changes),reinitializations=reacquire,controller_wall_s=elapsed))
  del controllers,c,dino,saved,loaded,samples,commands,packet,diagnostic,target,lane_model;gc.collect();torch.cuda.empty_cache()
 atomic_json(output/'result.json',dict(passed=True,utc=time.time(),rows=rows,physics_episodes=0,training_updates=0,scope='Recorded training history with actual issued-action feedback; no autonomous gain or complete physical-loop timing claim'))
 print(json.dumps(dict(passed=True,roles=[r['role'] for r in rows])))
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);run(parser.parse_args().output.resolve())
