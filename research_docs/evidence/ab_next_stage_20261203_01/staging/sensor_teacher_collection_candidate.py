"""Staged sensor-conditioned expert collection; no preparation/dispatch implicit."""
import argparse,time,json
from pathlib import Path
import numpy as np
from tools.ab_next_stage import PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json

def worker(root):
 import torch
 from tools.tight_state import environment
 from tools.tight_sensor_expert import calibration
 from visuotactile import state_benchmark
 from visuotactile.position_control import ExpertPositionBridge
 from visuotactile.native_evaluation import exit_completed_kit_worker
 from visuotactile.sensor_expert_bridge import ActorBridge
 from visuotactile.sensor_reinitialization import ReinitializingTracker
 from scripts.tight_layout_20261116.pilot import geometry
 from tools.tight_machine_review import watchdog
 torch.set_num_threads(2);plan=read(root/'plan.json');s=read(root/'session.json');watchdog(root)
 assert plan['kind']=='sensor_conditioned_executed_teacher_collection_v1'
 assert all(x['split']=='train' for x in plan['specs'])
 assert plan['final_test_opened'] is False
 for p,digest in plan['source_sha256'].items():assert sha256(p)==digest,p
 app,env,player,lease=environment(root,evaluation=False,startup_diagnostics=True)
 atomic_json(root/'initialization.json',dict(utc=time.time(),pid=__import__('os').getpid()))
 env.speed_config=dict(ExpertPositionBridge.speed_scheme)
 original_prepare=state_benchmark.prepare;current={};rows=[]
 def observed_prepare(env,isolated,spec,source,output):
  result=original_prepare(env,isolated,spec,source,output);geometry(env,output)
  c=calibration(env);atomic_json(output/'sensor_calibration.json',c)
  current.clear();current.update(output=output,bridge=ActorBridge(c),tracker=ReinitializingTracker(c),tick=0,records=[])
  return result
 state_benchmark.prepare=observed_prepare
 def sensor_actor(packet):
  start=time.perf_counter();b=current['bridge'];tick=current['tick']
  prop=packet['proprio'][0].detach().cpu().numpy();target=packet['actuator_target_rad'][0].detach().cpu().numpy()
  g=b.robot_geometry(prop);obj,hole,quality=current['tracker'].update(packet['image'][0].detach().cpu().numpy(),packet['depth_valid'][0].detach().cpu().numpy(),b.camera_poses(g),g,tick)
  b.advance(obj,hole,tick);goal=b.goal(hole);actor=b.build(prop,target,obj,goal,g)
  current['records'].append(dict(tick=tick,object_est=obj.tolist(),hole_est=hole.tolist(),goal_est=goal.tolist(),stage=b.stage,near_count=b.near_count,actor=actor.tolist(),quality=quality,wall_s=time.perf_counter()-start,camera_time_s=packet['camera_time_s'][0].tolist(),control_time_s=float(packet['time_s'][0])))
  current['tick']+=1
  if tick%30==0:atomic_json(current['output']/'estimate_progress.json',dict(tick=tick,utc=time.time()))
  return torch.from_numpy(actor[None])
 for spec in plan['specs']:
  assert spec['family'] in plan['registered_train_families']
  result=state_benchmark.trial(env,lease,root/spec['identity'],spec,{},player,s['expert_checkpoint'],expert_speed=dict(ExpertPositionBridge.speed_scheme),video=bool(spec.get('video',False)),capture_dataset=True,actor_observation_provider=sensor_actor)
  atomic_json(current['output']/'sensor_actor_records.json',current['records'])
  rows.append(result);atomic_json(root/'results.json',rows)
 atomic_json(root/'result.json',dict(software_complete=True,utc=time.time(),rows=rows,scope='Executed sensor-conditioned expert opportunities; never A/B autonomous success; no admission by this worker'))
 exit_completed_kit_worker(root)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();worker(a.output.resolve())
