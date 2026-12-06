"""CPU-only overlap of closed-source geometry reconstruction with ongoing physics.

No labels are admitted. Immutable entries are later checked against the closed
collection admission before an accepted cache can be used in formal learning.
"""
import importlib.util,json,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import torch
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
OUT=ROOT/'sensor_takeover01_geometry_staged_v1';COLLECTION=ROOT/'sensor_takeover01_attempt01';SCRIPT=ROOT/'staging/sensor_takeover01/data_pipeline.py'
def replay(task):
 spec=importlib.util.spec_from_file_location('sensor_takeover_cache',SCRIPT);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);m.GEOMETRY=OUT
 return m.replay(task)
def main():
 torch.set_num_threads(1);assert not torch.cuda.is_initialized();OUT.mkdir(exist_ok=False);began=time.time()
 dependencies={str(PROJECT/name):sha256(PROJECT/name) for name in ['visuotactile/sensor_feedback.py','visuotactile/sensor_pose.py','visuotactile/sensor_reinitialization.py','visuotactile/sensor_expert_bridge.py']}
 registration=dict(utc=time.time(),source_sha256=dependencies,pipeline_script_sha256=sha256(SCRIPT),prior_cache_completion_sha256=sha256(ROOT/'sensor_geometry_sensor_teacher01_v1/complete.json'),max_cpu_workers=2,formal_training=False,no_labels_admitted=True)
 atomic_json(OUT/'registration.json',registration);known=set();pending={};rows=[];errors=[];illegal=[]
 with ProcessPoolExecutor(max_workers=2) as pool:
  while True:
   transition=read(COLLECTION/'transition.json')
   for attempt in transition['attempts']:
    root=Path(attempt['root']);plan=read(root/'plan.json')
    for spec in plan['specs']:
     identity=spec['identity'];path=root/identity
     if identity in known or not (path/'result.json').exists():continue
     result=read(path/'result.json')
     if not result.get('software_complete'):continue
     if not result['legal']:known.add(identity);illegal.append(identity);continue
     if not (path/'sensor_actor_records.json').exists():continue
     source=Path(result['dataset_capture']['path']);assert sha256(source)==result['dataset_capture']['sha256']
     entry=dict(path=str(source),episode=identity,length=result['steps'],source_sha256=result['dataset_capture']['sha256'])
     pending[pool.submit(replay,(identity,entry))]=identity;known.add(identity)
   for future,identity in list(pending.items()):
    if not future.done():continue
    try:rows.append(future.result())
    except Exception as exc:errors.append(dict(identity=identity,error=repr(exc)))
    del pending[future]
   atomic_json(OUT/'progress.json',dict(utc=time.time(),completed=len(rows),pending=len(pending),observed_closed=len(known),illegal=illegal,errors=errors))
   if 'finished_utc' in transition and not pending:break
   time.sleep(2)
 assert not torch.cuda.is_initialized()
 for path,digest in dependencies.items():assert sha256(path)==digest
 atomic_json(OUT/'complete.json',dict(complete=not errors,utc=time.time(),episodes=rows,illegal=illegal,errors=errors,wall_s=time.time()-began,formal_updates=0,new_physics=0,no_labels_admitted=True,source_registration_sha256=sha256(OUT/'registration.json')))
 print(json.dumps(dict(completed=len(rows),errors=errors,wall_s=time.time()-began)))
if __name__=='__main__':main()
