"""Staged real CUDA command/history parity of synchronous estimator threads."""
import argparse,copy,gc,importlib.util,json,time
from pathlib import Path
import numpy as np,torch
from tools.ab_next_stage import ROOT,read
from tools.tight_fresh_forensics_gate import load_source,controller_state,compare
from visuotactile.gpu_batch_controller import GPUBatchedResidualController
from visuotactile.models.native_vision import NativeDinoSpatial
from visuotactile.state_resources import lease_for
from visuotactile.precision import state_fp32
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json

def load_module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def run(output):
 state_fp32();torch.set_num_threads(2);lease=lease_for(output);reg=read(output/'registration.json');rows=[]
 for source,digest in reg['source_sha256'].items():assert sha256(source)==digest,source
 stage=ROOT/'staging/sensor_thread_runtime'
 implementation=load_module('visuotactile.staged_gpu_sensor_threads',stage/'gpu_batch_controller.py')
 executor_module=load_module('staged_sensor_lane_executor',stage/'sensor_lane_executor.py')
 for role,k in [('A',6),('B',3)]:
  binding=reg['models'][role];path=Path(binding['backend']);assert sha256(path)==binding['backend_sha256']
  saved=torch.load(path,map_location='cpu',weights_only=False);assert sha256(reg['source_data'][role])==reg['source_data_sha256'][role];data=read(reg['source_data'][role]);ids=reg['identities'];ticks=595
  assert len(ids)==2 and set(ids)<=set(data['splits']['train'])
  loaded=[load_source(data['entries'][i],i,ticks) for i in ids]
  expected_root=Path(reg['expected_cache_root']);assert sha256(expected_root/'complete.json')==reg['expected_cache_completion_sha256']
  index={x['identity']:x for x in read(expected_root/'complete.json')['episodes']}
  for identity in ids:assert sha256(index[identity]['cache'])==index[identity]['cache_sha256']
  expected=[np.load(index[i]['cache'])['condition'][:ticks].copy() for i in ids]
  metadata=copy.deepcopy(loaded[0][0]);metadata['joint_limits_rad']=[x[0]['joint_limits_rad'][0] for x in loaded]
  for view in range(3):
   for key in ['pos_env','quat_ros_wxyz','intrinsics']:metadata['cameras'][view][key]=[copy.deepcopy(x[0]['cameras'][view][key][0]) for x in loaded]
  metadata['execution_adapter']=saved['configuration']['execution_adapter'];controllers={}
  with lease.block():
   dino=NativeDinoSpatial().cuda().eval()
   for name,cls in [('serial',GPUBatchedResidualController),('parallel',implementation.GPUBatchedResidualController)]:
    c=cls(saved,metadata,dino,2,neural_batch=True,scheduler_index_mode='host',vision_microbatch=2,planning_stride=k)
    if name=='parallel':c.sensor_lane_executor=executor_module.SensorLaneExecutor(executor_module.PROFILE)
    controllers[name]=c
  elapsed={name:[] for name in controllers};maximum=0.
  try:
   for tick in range(ticks):
    samples=[x[1][tick] for x in loaded];packet={key:torch.cat([s[0][key] for s in samples]).cuda() for key in samples[0][0]}
    packet['depth_m']=packet['image'][:,:,3:4].clone();diagnostic={key:torch.cat([s[1][key] for s in samples]) for key in samples[0][1]};target=torch.cat([s[2] for s in samples]);commands={}
    with lease.block():
     for name in (['serial','parallel'] if tick%2==0 else ['parallel','serial']):
      c=controllers[name];torch.cuda.synchronize();began=time.perf_counter();commands[name]=c.act(packet,diagnostic,[True,True]);torch.cuda.synchronize();elapsed[name].append(dict(tick=tick,wall_s=time.perf_counter()-began,planning=tick%k==0))
     delta=float((commands['serial']-commands['parallel']).abs().max());maximum=max(maximum,delta);assert torch.equal(commands['serial'],commands['parallel']) and torch.isfinite(commands['parallel']).all(),(role,tick,delta)
     for a,b in zip(controllers['serial'].lanes,controllers['parallel'].lanes):assert compare('all_controller_history',controller_state(a),controller_state(b))['bitwise_equal']
     for c in controllers.values():
      for lane,lane_model in enumerate(c.lanes):
       observed=np.asarray(lane_model.sensor_geometry.records[-1]['condition'],dtype=np.float32);assert np.array_equal(observed,expected[lane][tick]),(role,lane,tick)
       lane_model.base.command=target[lane:lane+1].to(c.device).clone()
      c.observe_execution(dict(position_requested_rad=target,position_applied_rad=target,episode_id=packet['episode_id'],step_id=packet['step_id']),[True,True])
    atomic_json(output/'progress.json',dict(role=role,tick=tick))
  finally:controllers['parallel'].sensor_lane_executor.close()
  summary=[]
  for mode in elapsed:
   for phase in ['all','planning','ordinary']:
    v=[r['wall_s'] for r in elapsed[mode] if r['tick']>=12 and (phase=='all' or r['planning']==(phase=='planning'))]
    summary.append(dict(mode=mode,phase=phase,n=len(v),p50_s=float(np.quantile(v,.5)),p95_s=float(np.quantile(v,.95))))
  rows.append(dict(role=role,ticks=ticks,lanes=2,backend_sha256=sha256(path),conditions_match_offline=True,complete_commands_and_state_exact=True,max_command_error_rad=maximum,controller_wall_s=elapsed,summary=summary,executor_closed=True))
  del controllers,c,dino,saved,loaded,samples,commands,packet,diagnostic,target,lane_model;gc.collect();torch.cuda.empty_cache()
 atomic_json(output/'result.json',dict(passed=True,utc=time.time(),rows=rows,physics_episodes=0,training_updates=0,scope='Actual recorded histories with CUDA input/encoder/planner/backend and issued-action feedback; alternate call order, timing excludes physical rendering/stepping; no autonomous benefit claim'))
 print(json.dumps(dict(passed=True,roles=[r['role'] for r in rows])))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.output.resolve())
