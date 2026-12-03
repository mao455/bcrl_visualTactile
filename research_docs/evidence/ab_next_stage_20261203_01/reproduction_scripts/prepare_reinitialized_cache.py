"""Independent sensor cache; reuse only histories whose deterministic trigger never fires."""
import json,time,importlib.util,shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,torch
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
R=Path('outputs/visuotactile/run/ab_next_stage_20261203_01').resolve();OLD=R/'sensor_geometry_cache_correction_v1';OUT=R/'sensor_geometry_reinitialize_v1'
SCRIPT=R/'staging/probe_sensor_reinitialize.py'
spec=importlib.util.spec_from_file_location('reinit_cache_worker',SCRIPT);worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
# Fork workers inherit this module; source estimator remains staged and immutable.
worker.O=OUT

def run(identity):return worker.worker(identity)
if __name__=='__main__':
 OUT.mkdir(exist_ok=False);started=time.time();old=json.loads((OLD/'complete.json').read_text());registration=json.loads((OLD/'registration.json').read_text())
 session=json.loads((R/'session.json').read_text());assert time.time()<session['deadline']
 registration.update(utc=started,variant='current_sensor_lost5_reinitialize12_v1',previous_cache=str(OLD),previous_completion_sha256=sha256(OLD/'complete.json'),
  estimator_extension=dict(version='current_sensor_lost5_reinitialize12_v1',source=str(R/'staging/sensor_reinitialize_candidate.py'),source_sha256=sha256(R/'staging/sensor_reinitialize_candidate.py'),stale_trigger=5,minimum_interval=12,minimum_red_points=40,maximum_rmse_m=.004,maximum_p90_m=.006),
  normalization_reused_from=str(OLD/'normalization.npz'),normalization_scope='Frozen original78train estimated geometry affine; isolates estimator changes; no validation moments',
  no_truth_inputs=True,formal_training_started=False,final_test_opened=False)
 atomic_json(OUT/'registration.json',registration);atomic_json(OUT/'session.json',dict(session,resource_root=str(OUT),owned_worker_roots=[str(OUT)]))
 (OUT/'normalization.npz').symlink_to(OLD/'normalization.npz')
 pilot=R/'sensor_reinitialize_pilot01';pilotrows={r['identity']:r for r in json.loads((pilot/'complete.json').read_text())['rows']}
 rows=[];tasks=[];lookup={r['identity']:r for r in old['episodes']}
 def admit(identity,result,source):
  original=lookup[identity];path=OUT/(identity+'.npz')
  if source!=path:path.symlink_to(source)
  row=dict(original,cache=str(path),cache_sha256=sha256(path),reused_exact=False,reinitialized_estimator=True,
   lost=result['lost_ticks'],maximum_stale_ticks=result['maximum_stale_ticks'],reinitializations=result['reinitializations'],
   wall_s=result['wall_s'],estimator_p50_s=result['p50_s'],estimator_p95_s=result['p95_s'])
  atomic_json(OUT/(identity+'.json'),row);rows.append(row)
 for original in old['episodes']:
  i=original['identity']
  if original['maximum_stale_ticks']<5:
   path=OUT/(i+'.npz');path.symlink_to(Path(original['cache']).resolve())
   row=dict(original,cache=str(path),reused_exact=True,reinitialized_estimator=True,reinitializations=[],reuse_reason='Original all stale<5; new trigger cannot fire on identical causal prefix')
   atomic_json(OUT/(i+'.json'),row);rows.append(row)
  elif i in pilotrows:admit(i,pilotrows[i],pilot/(i+'.npz'))
  else:tasks.append(i)
 assert len(tasks)==9 and len(rows)==75
 with ProcessPoolExecutor(max_workers=2) as pool:
  futures={pool.submit(run,i):i for i in tasks}
  for future in as_completed(futures):
   i=futures[future];result=future.result();admit(i,result,OUT/(i+'.npz'))
   atomic_json(OUT/'progress.json',dict(completed=len(rows),total=84,utc=time.time()))
 assert len(rows)==84 and not torch.cuda.is_initialized()
 atomic_json(OUT/'complete.json',dict(utc=time.time(),episodes=rows,train=78,validation=6,reused_untriggered=72,pilot_reused=3,reconstructed=9,
  normalization_population='Frozen old78train estimated geometry affine; validation excluded',normalization_sha256=sha256(OUT/'normalization.npz'),
  frames=sum(x['frames'] for x in rows),wall_s=time.time()-started,test_opened=False,source_extension=registration['estimator_extension'],production_changed=False))
 print(json.dumps(dict(completed=len(rows),wall_s=time.time()-started,attempts=sum(len(x['reinitializations']) for x in rows))))
