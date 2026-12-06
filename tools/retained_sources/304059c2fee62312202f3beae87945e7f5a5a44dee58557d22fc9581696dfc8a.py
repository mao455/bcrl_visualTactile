"""Prepare optional repaired estimates on the same116 histories, without changing active training."""
import importlib.util,json,time,shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,torch
from tools.ab_next_stage import ROOT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
OLD=ROOT/'sensor_geometry_cache_r04_v1';OUT=ROOT/'sensor_geometry_reinitialize_r04_v1';PREVIOUS=ROOT/'sensor_geometry_reinitialize_r02_v1'
DATA=ROOT/'correction_round04_attempt01/learning_data_attempt02/A/state_data/data.json'
SCRIPT=ROOT/'staging/probe_sensor_reinitialize.py';spec=importlib.util.spec_from_file_location('reinit_worker',SCRIPT);worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker);worker.DATA=DATA;worker.O=OUT

def run(identity):return worker.worker(identity)
def main():
 assert not torch.cuda.is_initialized();OUT.mkdir(exist_ok=False);began=time.time();old=read(OLD/'complete.json');data=read(DATA)
 registration=read(OLD/'registration.json');extension=read(PREVIOUS/'registration.json')['estimator_extension']
 assert sha256(extension['source'])==extension['source_sha256']
 registration.update(utc=began,variant=extension['version'],previous_cache=str(OLD),previous_completion_sha256=sha256(OLD/'complete.json'),
  estimator_extension=extension,no_truth_inputs=True,formal_training_started=False,final_test_opened=False,
  normalization_reused_from=str(OLD/'normalization.npz'),scope='Optional off-policy same-source estimator cache only; active original-estimate110 training and evaluation unchanged')
 atomic_json(OUT/'registration.json',registration);shutil.copy2(OLD/'normalization.npz',OUT/'normalization.npz')
 previous={r['identity']:r for r in read(PREVIOUS/'complete.json')['episodes']};pilots={r['identity']:r for r in read(ROOT/'r04_sensor_reinitialize_pilot01/complete.json')['rows']}
 lookup={r['identity']:r for r in old['episodes']};rows=[];tasks=[]
 def admit(i,row,source,reason):
  assert lookup[i]['source_sha256']==data['entries'][i]['source_sha256'];p=OUT/(i+'.npz')
  if p!=source:p.symlink_to(Path(source).resolve())
  out=dict(row,identity=i,source_sha256=lookup[i]['source_sha256'],cache=str(p),cache_sha256=sha256(p),reuse_reason=reason,reinitialized_estimator=True)
  with np.load(p) as z:assert z['condition'].shape==(lookup[i]['frames'],52) and np.isfinite(z['condition']).all()
  atomic_json(OUT/(i+'.json'),out);rows.append(out)
 def admit_reconstructed(i,r,source,reason):
  admit(i,dict(lookup[i],lost=r['lost_ticks'],maximum_stale_ticks=r['maximum_stale_ticks'],reinitializations=r['reinitializations'],wall_s=r['wall_s'],estimator_p50_s=r['p50_s'],estimator_p95_s=r['p95_s']),source,reason)
 for i,entry in lookup.items():
  assert sha256(entry['cache'])==entry['cache_sha256']
  if i in previous:
   prior=previous[i];assert prior['source_sha256']==entry['source_sha256'] and sha256(prior['cache'])==prior['cache_sha256'];admit(i,prior,Path(prior['cache']),'Previously reconstructed same source and identical estimator extension')
  elif entry['maximum_stale_ticks']<5:admit(i,dict(entry,reinitializations=[]),Path(entry['cache']),'Original entire causal history stale<5, trigger cannot fire')
  elif i in pilots:admit_reconstructed(i,pilots[i],ROOT/'r04_sensor_reinitialize_pilot01'/(i+'.npz'),'Same-source completed actual-sensor pilot')
  else:tasks.append(i)
 with ProcessPoolExecutor(max_workers=2) as pool:
  futures={pool.submit(run,i):i for i in tasks}
  for future in as_completed(futures):
   i=futures[future];admit_reconstructed(i,future.result(),OUT/(i+'.npz'),'New optional current-sensor reconstruction')
   atomic_json(OUT/'progress.json',dict(utc=time.time(),completed=len(rows),total=len(lookup)))
 assert len(rows)==116 and set(r['identity'] for r in rows)==set(data['splits']['train']+data['splits']['validation'])
 assert sha256(OUT/'normalization.npz')==sha256(OLD/'normalization.npz') and not torch.cuda.is_initialized()
 atomic_json(OUT/'complete.json',dict(utc=time.time(),episodes=rows,train=110,validation=6,frames=sum(r['frames'] for r in rows),
  reconstructed=len(tasks),source_extension=extension,normalization_sha256=sha256(OUT/'normalization.npz'),wall_s=time.time()-began,
  test_opened=False,production_changed=False,formal_training_updates=0))
 print(json.dumps(dict(completed=len(rows),reconstructed=len(tasks),attempts=sum(len(r['reinitializations']) for r in rows),wall_s=time.time()-began)))
if __name__=='__main__':main()
