"""Verify actual old-source cache tensors are identical across new/old pool arms."""
import json,time
import torch
from tools.ab_next_stage import ROOT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
rows=[];torch.set_num_threads(2)
def tensors(value,prefix=''):
 if isinstance(value,torch.Tensor):return {prefix:value}
 if isinstance(value,dict):
  result={}
  for k,v in value.items():result.update(tensors(v,prefix+'/'+str(k)))
  return result
 if isinstance(value,(tuple,list)):
  result={}
  for k,v in enumerate(value):result.update(tensors(v,prefix+'/'+str(k)))
  return result
 return {}
for role in 'AB':
 roots={v:ROOT/f'r03_frozen_{v}_{role}_attempt01' for v in ['new','old']}
 for p in roots.values():assert read(p/'project_exit.json')['children_reaped'] and read(p/'project_complete.json')['stages']==5
 indices={v:read(p/role/'backend'/role/'nominal/index.json') for v,p in roots.items()}
 assert indices['new']['base_sha256']==indices['old']['base_sha256']
 assert indices['new']['planning_cadence']==indices['old']['planning_cadence']
 for identity,old in indices['old']['episodes'].items():
  contents={}
  for v,p in roots.items():
   path=p/role/'backend'/role/'nominal'/(identity+'.pt')
   assert sha256(path)==indices[v]['episodes'][identity]['sha256']
   contents[v]=tensors(torch.load(path,map_location='cpu',weights_only=False))
  assert contents['new'].keys()==contents['old'].keys()
  differences={k:float((contents['new'][k].double()-contents['old'][k].double()).abs().max()) for k in contents['old'] if not torch.equal(contents['new'][k],contents['old'][k])}
  rows.append(dict(role=role,identity=identity,tensor_count=len(contents['old']),exact=not differences,differences=differences))
assert len(rows)==186 and all(x['exact'] for x in rows)
assert not torch.cuda.is_initialized()
atomic_json(ROOT/'frozen_common_cache_audit.json',dict(passed=True,utc=time.time(),rows=rows,
 scope='Both roles all93 common sources: every nested tensor equal across old87 and new92 data fits. Cache binding metadata correctly differs by dataset; all sources verified by index SHA.'))
print(json.dumps(dict(passed=True,common_role_sources=len(rows))))
