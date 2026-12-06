"""Prepare explicit parallel CPU estimator scheduling, no production install."""
import ast
from tools.ab_next_stage import ROOT,PROJECT
stage=ROOT/'staging/sensor_thread_runtime';stage.mkdir(exist_ok=False)
module='''"""Synchronous current-frame geometry across independent CPU lanes."""
from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np
PROFILE={'version':'synchronous_cpu_sensor_lanes_v1','threads':2,'current_tick_required':True,'queue_depth_per_lane':1,'wait_before_policy':True,'timing_scope':'CPU packet transfers plus both estimator tasks; no asynchronous old observation reuse'}
class SensorLaneExecutor:
 def __init__(self,profile):
  if profile!=PROFILE:raise ValueError('Unregistered sensor scheduling')
  self.pool=ThreadPoolExecutor(max_workers=2,thread_name_prefix='tight_sensor');self.rows=[];self.closed=False
 def observe(self,sensors,packet,ids):
  if self.closed or len(sensors)!=len(ids) or not ids or len(set(ids))!=len(ids) or len({id(x) for x in sensors})!=len(sensors):raise ValueError('Independent live sensor lanes required')
  start=time.perf_counter()
  # All CUDA work stays on the owner thread; workers only see independent CPU copies.
  selected={k:packet[k][ids].detach().cpu().numpy().copy() for k in ('image','depth_valid','proprio','actuator_target_rad','episode_id','step_id')}
  transfer_done=time.perf_counter()
  packets=[dict(image=selected['image'][i],depth_valid=selected['depth_valid'][i],proprio=selected['proprio'][i],actuator_target_rad=selected['actuator_target_rad'][i],episode_id=int(selected['episode_id'][i]),step_id=int(selected['step_id'][i])) for i in range(len(ids))]
  if len(ids)>1:
   futures=[self.pool.submit(s.observe,**p) for s,p in zip(sensors,packets)]
   try:values=[f.result() for f in futures]
   except BaseException:
    for f in futures:
     try:f.result()
     except BaseException:pass
    raise
  else:values=[sensors[0].observe(**packets[0])]
  for sensor,p in zip(sensors,packets):
   if sensor.episode!=p['episode_id'] or sensor.next_tick!=p['step_id']+1:raise ValueError('Current observation not consumed exactly once')
  self.rows.append(dict(lanes=list(ids),episodes=selected['episode_id'].reshape(-1).tolist(),steps=selected['step_id'].reshape(-1).tolist(),transfer_s=transfer_done-start,estimation_s=time.perf_counter()-transfer_done,wall_s=time.perf_counter()-start))
  return np.stack(values)
 def close(self):
  if not self.closed:self.pool.shutdown(wait=True,cancel_futures=True);self.closed=True
'''
ast.parse(module);(stage/'sensor_lane_executor.py').write_text(module)
p=PROJECT/'visuotactile/gpu_batch_controller.py';s=p.read_text();(stage/'original_gpu_batch_controller.py').write_text(s)
old="""                observed=[]
                for c,lane,tick in zip(controllers,ids,clocks):
                    sensor_time=c.timings.begin('sensor_geometry',tick)
                    observed.append(torch.from_numpy(c.sensor_geometry.packet(packet,lane)))
                    c.timings.finish(sensor_time)
                inputs['sensor_geometry']=torch.stack(observed).to(device)[:,None]"""
new="""                if hasattr(self,'sensor_lane_executor'):
                    sensor_times=[c.timings.begin('sensor_geometry_parallel_batch',tick) for c,tick in zip(controllers,clocks)]
                    observed=self.sensor_lane_executor.observe([c.sensor_geometry for c in controllers],packet,ids)
                    for c,token in zip(controllers,sensor_times):c.timings.finish(token)
                    inputs['sensor_geometry']=torch.from_numpy(observed).to(device)[:,None]
                else:
"""+'\n'.join('    '+line for line in old.splitlines())
assert s.count(old)==1;s=s.replace(old,new);ast.parse(s);(stage/'gpu_batch_controller.py').write_text(s)
print(stage)
