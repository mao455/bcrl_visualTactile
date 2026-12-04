"""Staged actual sensor-teacher takeovers on complete student histories; not yet installed or dispatched."""
import argparse,time,json
from pathlib import Path
import numpy as np,torch
from tools.ab_next_stage import PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json

class SensorActorStream:
 def __init__(self,calibration):
  from visuotactile.sensor_expert_bridge import ActorBridge
  from visuotactile.sensor_reinitialization import ReinitializingTracker
  self.bridge=ActorBridge(calibration);self.tracker=ReinitializingTracker(calibration);self.tick=0;self.records=[]
 def observe(self,packet):
  start=time.perf_counter();b=self.bridge;tick=self.tick
  prop=packet['proprio'][0].detach().cpu().numpy();target=packet['actuator_target_rad'][0].detach().cpu().numpy()
  g=b.robot_geometry(prop);obj,hole,quality=self.tracker.update(packet['image'][0].detach().cpu().numpy(),packet['depth_valid'][0].detach().cpu().numpy(),b.camera_poses(g),g,tick)
  b.advance(obj,hole,tick);goal=b.goal(hole);actor=b.build(prop,target,obj,goal,g)
  self.records.append(dict(tick=tick,object_est=obj.tolist(),hole_est=hole.tolist(),goal_est=goal.tolist(),stage=b.stage,near_count=b.near_count,actor=actor.tolist(),quality=quality,wall_s=time.perf_counter()-start,camera_time_s=packet['camera_time_s'][0].tolist(),control_time_s=float(packet['time_s'][0])))
  self.tick+=1
  return torch.from_numpy(actor[None])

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
 assert plan['kind']=='sensor_conditioned_executed_teacher_takeover_v1'
 source=read(plan['source_data']);assert sha256(plan['source_data'])==plan['source_data_sha256']
 pair=plan['pair'];checkpoint=pair['backend'];assert sha256(checkpoint)==pair['backend_sha256'] and sha256(pair['frontend'])==pair['frontend_sha256']
 saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
 assert state_benchmark.dagger_policy_identity(saved,checkpoint)==pair
 from visuotactile.inference_planning import backend_planning_profile
 assert backend_planning_profile(saved,plan['K'])==plan['inference_planning']
 declaration=plan['collection_registration'];assert sha256(declaration['path'])==declaration['sha256']
 registered=read(declaration['path']);own=[x for x in registered['cases'] if x['role']==plan['role']]
 assert registered['pairs'][plan['role']]==pair and [x['spec'] for x in own]==plan['specs']
 assert {x['name']:x['dagger'] for x in own}==plan['takeovers']
 for spec in plan['specs']:state_benchmark.dagger_configuration(plan['takeovers'][spec['identity']],spec,source)
 assert all(x['split']=='train' for x in plan['specs'])
 assert plan['final_test_opened'] is False
 from visuotactile.training_expansion import read_registry
 registry=read_registry(plan['training_expansion_registry'])
 assert set(plan['registered_train_families'])==set(registry['families'])
 assert len({x['identity'] for x in plan['specs']})==len(plan['specs'])
 for spec in plan['specs']:
  row=registry['families'][spec['family']]
  assert spec['seed']==row['seed'] and spec['narrow_reset']==row['narrow_reset'] and spec['initial_configuration_sha256']==row['configuration_sha256']
 assert sha256(s['expert_checkpoint'])==s['expert_sha256']==plan['expert_sha256']
 for p,digest in plan['source_sha256'].items():assert sha256(p)==digest,p
 app,env,player,lease=environment(root,evaluation=False,startup_diagnostics=True)
 atomic_json(root/'initialization.json',dict(utc=time.time(),pid=__import__('os').getpid()))
 original_prepare=state_benchmark.prepare;original_metadata=env.research_metadata;current={};rows=[];active_spec={}
 def bound_metadata():
  value=original_metadata()
  if active_spec:
   value.update(training_expansion=plan['training_expansion_registry'],source_identity=active_spec['source_identity'],initial_configuration_sha256=active_spec['initial_configuration_sha256'],trajectory_kind='expert_takeover_v1',teacher_observation_source='repaired_rgbd_fk_actor140_v1')
  return value
 env.research_metadata=bound_metadata
 def observed_prepare(env,isolated,spec,source,output):
  result=original_prepare(env,isolated,spec,source,output);geometry(env,output)
  c=calibration(env);atomic_json(output/'sensor_calibration.json',c)
  current.clear();current.update(output=output,stream=SensorActorStream(c))
  return result
 state_benchmark.prepare=observed_prepare
 def sensor_actor(packet):
  actor=current['stream'].observe(packet)
  if current['stream'].tick%30==0:atomic_json(current['output']/'estimate_progress.json',dict(tick=current['stream'].tick,utc=time.time()))
  return actor
 for spec in plan['specs']:
  assert spec['family'] in plan['registered_train_families']
  active_spec.clear();active_spec.update(spec)
  result=state_benchmark.trial(env,lease,root/spec['identity'],spec,source,player,checkpoint,saved=saved,position=True,expert_checkpoint=s['expert_checkpoint'],dagger=plan['takeovers'][spec['identity']],video=False,capture_dataset=True,actor_observation_provider=sensor_actor,scheduler_index_mode='host',planning_stride=plan['K'])
  atomic_json(current['output']/'sensor_actor_records.json',current['stream'].records)
  if result.get('legal'):
   assert len(current['stream'].records)==result['steps']
  else:assert not current['stream'].records
  rows.append(result);atomic_json(root/'results.json',rows)
 atomic_json(root/'result.json',dict(software_complete=True,utc=time.time(),rows=rows,scope='Actual student prefix followed only on registered trigger by sensor-conditioned executed teacher; not A/B autonomous success; no admission by this worker'))
 exit_completed_kit_worker(root)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();worker(a.output.resolve())
