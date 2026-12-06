"""CPU-only probes in temporary roots. Never call watcher.main or active schedules."""
import importlib.util,json,sys,tempfile,time
from pathlib import Path
from visuotactile.state_resources import FullLease,owned_command_root
from tools.tight_paired_dagger import ROOT,AUDIT
spec=importlib.util.spec_from_file_location('watch_review',AUDIT/'resource_watch.py')
watch=importlib.util.module_from_spec(spec);spec.loader.exec_module(watch)
results={}
results['ownership']={}
for name,module,args in [('DP','tools.tight_paired_learning',['frontend','--root',str(ROOT/'common180_parents'),'--role','A']),('rear','tools.tight_paired_learning',['rear-train','--root',str(ROOT/'common180_parents/A/backend/A')]),('collection','tools.tight_paired_collection',['worker','--output',str(ROOT/'collection')]),('evaluation','tools.tight_paired_evaluate',['worker','--output',str(ROOT/'evaluation/test/wave00')])]:
 results['ownership'][name]=owned_command_root(['/python','-m',module,*args],[ROOT],cwd=ROOT)
results['watch_decision_stale_owner']=watch.decision([dict(utc_epoch=time.time()-9,external_gpu_processes=[])],time.time())
results['pause_groups']=watch.PAUSES
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp)
 (p/'session.json').write_text(json.dumps(dict(resource_policy='full_gpu_v1',deadline=time.time()+60,training_deadline=time.time()+60,reserve_bytes=0,resources=dict(min_ram_gib=0,min_gpu_free_mib=0),residual_pair=dict(groups=['A']))))
 (p/'shared_resources.json').write_text(json.dumps(dict(utc_epoch=time.time(),ram_available_bytes=100,gpu_free_mib=100)))
 (p/'concurrency.json').write_text(json.dumps(dict(pause_groups=watch.PAUSES)))
 argv=sys.argv
 try:
  sys.argv=['python','--root',str(p/'A')]
  lease=FullLease(p,deadline=time.time()+1)
  with lease.block(cuda=False):results['rear_A_yielded_despite_watcher_pause']=True
  sys.argv=['python','--root',str(p)]
  lease=FullLease(p,deadline=time.time()+.1)
  try:
   with lease.block(cuda=False):results['DP_none_blocked']=False
  except TimeoutError:results['DP_none_blocked']=True
 finally:sys.argv=argv
print(json.dumps(results,indent=2))
(AUDIT/'resource_watch_review_probe.json').write_text(json.dumps(results,indent=2)+'\n')
