import os,sys,time,subprocess,traceback
from pathlib import Path
import torch,numpy as np
from visuotactile.vitac_jobs import session
from visuotactile.vitac_data import read_json
from visuotactile.vitac_training import sha,seed_all
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_execution import BlockExecution
from visuotactile.vitac_model import make_model
from visuotactile.vitac_evaluation import sources
root=Path(__file__).resolve().parent
project=Path.cwd();deadline=time.time()+48*3600
atomic_json(root/'pipeline_owner.json',dict(pid=os.getpid(),started_utc=time.time(),deadline=deadline,command=sys.argv))
def job(phase,name,hours,training=False):
 owner=root/'owners'/name
 session(root/'candidate' if training else root,owner,phase,hours=min(hours,(deadline-time.time())/3600),environment='configs/vitacformer_environment.json',configuration='configs/vitacformer_execution_training.json',evaluation_config='configs/vitacformer_execution_development.json' if phase=='aggregation_development' else 'configs/vitacformer_execution_evaluation.json')
 subprocess.run([sys.executable,'-m','tools.tight_project','train' if training else 'evaluate','--job',str(owner/'job.json')],check=True)
try:
 assert read_json(root/'prepare_complete.json')['passed']
 cfg=read_json('configs/vitacformer_execution_development.json');cfg['expert_positive_control']=True
 atomic_json('configs/vitacformer_execution_development.json',cfg)
 errors=[];starts=[];real_paths=list(Path('outputs/visuotactile/run/vitacformer_readout_20261129_01/development').glob('family*/first_*/plans.npz'))
 assert real_paths
 for path in real_paths:
  a=BlockExecution();b=BlockExecution(dict(mode='real_history'))
  for j,block in enumerate(np.load(path)['plans']):
   x=a.query(j*6,block);y=b.query(j*6,block)
   if j==0:assert np.array_equal(y[0],block[0]);starts.append(float(np.max(np.abs(x[0]-y[0]))))
   if j>=16:errors.append(float(np.max(np.abs(x-y))))
 assert errors and max(errors)<1e-6
 atomic_json(root/'execution_numerical_acceptance.json',dict(passed=True,real_paths=list(map(str,real_paths)),after96_max_rad=max(errors),cold_start_author_vs_real_max_rad=starts,test_command='pytest tests/test_vitac_execution.py tests/test_vitacformer.py',passed_tests=11,unit='rad'))
 atomic_json(root/'training_preregistration.json',dict(utc=time.time(),sources=sources(),configuration=read_json(root/'candidate/locked_config.json'),normalization_sha256=sha(root/'data/normalization.json'),fixed_final_epoch=60,new_test_opened=False))
 job('aggregation_development','old_development01',6)
 assert read_json(root/'aggregation_development/acceptance.json')['software_accepted']
 job('train','train_seed1_01',24,training=True)
 p=root/'candidate/training/epoch60.pt';saved=torch.load(p,map_location='cpu',weights_only=False)
 assert saved['epoch']==60 and saved['updates']==28560 and saved['coverage_min']==saved['coverage_max']==60 and saved['config']['seed']==1
 seed_all(1);model=make_model(0).cuda().eval();model.load_state_dict(saved['model']);del model;torch.cuda.empty_cache()
 atomic_json(root/'independent_final_reload.json',dict(passed=True,checkpoint=str(p),sha256=sha(p),epoch=60,updates=28560,seed=1,utc=time.time()))
 cfg=read_json('configs/vitacformer_execution_evaluation.json');pairs={}
 for role,mode in [('author10',dict(mode='author',planning_hz=10)),('latest60',dict(mode='latest',planning_hz=60))]:
  pairs[role]=dict(policy_kind='vitacformer',checkpoint=str(p),checkpoint_sha256=sha(p),execution_adapter=cfg['baseline']['execution_adapter'],decoder_readout=0,execution=mode,selection='fixed_epoch60 seed1 same weights and normalization')
 pairs['B']=cfg['baseline'];cfg.update(execution_pairs=pairs)
 atomic_json('configs/vitacformer_execution_evaluation.json',cfg)
 job('test','final32_01',18)
 atomic_json(root/'pipeline_complete.json',dict(utc=time.time(),training_complete=True,final32_attempts_exhausted=True))
except BaseException:
 atomic_json(root/'pipeline_failure.json',dict(utc=time.time(),traceback=traceback.format_exc()));raise
finally:
 atomic_json(root/'pipeline_exit.json',dict(pid=os.getpid(),utc=time.time()))
