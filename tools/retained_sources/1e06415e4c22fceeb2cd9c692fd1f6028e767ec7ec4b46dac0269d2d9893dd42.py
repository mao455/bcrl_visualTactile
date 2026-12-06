"""Compare real inherited nominal histories after extending the training pool."""
import json,time
from pathlib import Path
import torch
from tools.ab_next_stage import ROOT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
torch.set_num_threads(2);rows=[]
def compare(a,b,path=''):
 if isinstance(a,torch.Tensor):
  assert isinstance(b,torch.Tensor) and a.shape==b.shape and a.dtype==b.dtype,path
  return [(path,torch.equal(a,b),float((a-b).abs().max()) if a.numel() and a.is_floating_point() else 0.)]
 if isinstance(a,dict):
  assert a.keys()==b.keys(),path
  return [x for key in a for x in compare(a[key],b[key],path+'/'+key)]
 if isinstance(a,(list,tuple)):
  assert len(a)==len(b),path
  return [x for j,(av,bv) in enumerate(zip(a,b)) for x in compare(av,bv,path+'/'+str(j))]
 return []
for role in 'AB':
 old=ROOT/f'local_feedback_{role}_e60_attempt01'/role/'backend'/role
 new=ROOT/f'local_feedback_r04_{role}_e60_attempt01'/role/'backend'/role
 oi=read(old/'nominal/index.json');ni=read(new/'nominal/index.json')
 assert oi['base_sha256']==ni['base_sha256'] and oi['planning_cadence']==ni['planning_cadence']
 assert oi['statistics_sha256']==ni['statistics_sha256'] and oi['residual_statistics_sha256']==ni['residual_statistics_sha256']
 assert oi['data_sha256']!=ni['data_sha256'] and len(oi['episodes'])==98 and len(ni['episodes'])==116
 for identity,o in oi['episodes'].items():
  a=old/'nominal'/(identity+'.pt');b=new/'nominal'/(identity+'.pt')
  assert sha256(a)==o['sha256'] and sha256(b)==ni['episodes'][identity]['sha256']
  av=torch.load(a,map_location='cpu',weights_only=False);bv=torch.load(b,map_location='cpu',weights_only=False)
  assert av['cache_identity']['data_sha256']==oi['data_sha256'] and bv['cache_identity']['data_sha256']==ni['data_sha256']
  checks=compare(av,bv);assert all(x[1] for x in checks),(role,identity,[x for x in checks if not x[1]])
  rows.append(dict(role=role,identity=identity,tensor_fields=len(checks),all_tensors_exact=True,old_cache_sha256=o['sha256'],new_cache_sha256=ni['episodes'][identity]['sha256']))
assert len(rows)==196 and not torch.cuda.is_initialized()
atomic_json(ROOT/'r04_common_nominal_audit.json',dict(passed=True,utc=time.time(),rows=rows,common_role_sources=196,all_tensors_exact=True,distinct_data_bindings_correct=True,scope='All98 inherited full nominal histories per role; new18 histories separately generated and actual510-frame CUDA gate checked; no autonomous gain claim'))
print(json.dumps(dict(passed=True,common_role_sources=196)))
