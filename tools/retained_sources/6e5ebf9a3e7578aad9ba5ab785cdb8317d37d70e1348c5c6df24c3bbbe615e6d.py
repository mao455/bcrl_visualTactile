"""Rebind unchanged frozen predictions only after checking all underlying inputs."""
import argparse,copy,json,time
from pathlib import Path
import torch
from tools.ab_next_stage import read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.checkpointing import save

def equal(a,b):
 if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
 if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
 if isinstance(a,(tuple,list)):return type(a)==type(b) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
 return a==b

def reuse(root,role):
 reg=read(root/'registration.json');source=Path(reg['reuse_nominal_root']);rear=root/role/'backend'/role;cfg=read(rear/'configuration.json')['residual_pair'];old_cfg=read(source/'configuration.json')['residual_pair']
 assert read(source.parents[2]/'project_exit.json')['children_reaped'];old=read(source/'nominal/index.json');before=read(source/'state_data/data.json');after=read(rear/'state_data/data.json');destination=rear/'nominal'
 assert destination.is_dir() and not list(destination.iterdir())
 assert old['base_sha256']==cfg['bases'][role]['sha256']==reg['frontend_sha256'] and sha256(cfg['bases'][role]['checkpoint'])==old['base_sha256']
 assert old['planning_cadence']==cfg['planning_cadence']==old_cfg['planning_cadence']
 assert old['cache_offline_planning_profile']==cfg['cache_offline_planning_profile'] and old['frozen_visual_io']==cfg['frozen_visual_io']
 assert sha256(rear/'state_data/statistics.pt')==old['statistics_sha256']
 assert sha256(cfg['residual_statistics_path'])==old['residual_statistics_sha256']
 assert cfg['residual_normalization_identity']==old['residual_normalization_identity']
 assert cfg['fixed_residual_scales']==old_cfg['fixed_residual_scales']
 assert sha256(source/'state_data/data.json')==old['data_sha256']==after['source_data_sha256']
 assert before['splits']['train']==after['aggregation']['original_training_ids'] and before['splits']['validation']==after['splits']['validation']
 assert set(old['episodes'])==set(before['splits']['train']+before['splits']['validation'])
 old_numeric=torch.load(source/'state_data/numeric.pt',map_location='cpu',weights_only=False);new_numeric=torch.load(rear/'state_data/numeric.pt',map_location='cpu',weights_only=False)
 assert old_numeric['data_sha256']==old['data_sha256'] and new_numeric['data_sha256']==sha256(rear/'state_data/data.json')
 binding=dict(base_checkpoint_sha256=old['base_sha256'],statistics_sha256=old['statistics_sha256'],data_sha256=sha256(rear/'state_data/data.json'),residual_statistics_sha256=old['residual_statistics_sha256'])
 if cfg.get('visual_arithmetic_sha256') is not None:binding['visual_arithmetic_sha256']=cfg['visual_arithmetic_sha256']
 rows=[]
 for identity,item in old['episodes'].items():
  assert before['entries'][identity]==after['entries'][identity]
  for key,value in old_numeric['records'][identity].items():assert equal(value,new_numeric['records'][identity][key]),(identity,key)
  assert sha256(source/'state_data/perception'/(identity+'.pt'))==sha256(rear/'state_data/perception'/(identity+'.pt'))
  sourcepath=source/'nominal'/(identity+'.pt');assert sha256(sourcepath)==item['sha256'];payload=torch.load(sourcepath,map_location='cpu',weights_only=False)
  expected=dict(binding,data_sha256=old['data_sha256']);assert payload['cache_identity']==expected
  assert payload['planning_cadence']==cfg['planning_cadence'] and payload['cache_offline_planning_profile']==cfg['cache_offline_planning_profile']
  payload['cache_identity']=binding;target=destination/(identity+'.pt');save(target,payload)
  check=torch.load(target,map_location='cpu',weights_only=False);assert equal(payload,check)
  rows.append(dict(identity=identity,original_sha256=item['sha256'],rebound_sha256=sha256(target),all_tensor_payloads_unchanged=True))
 atomic_json(root/'nominal_partial_reuse.json',dict(complete=True,utc=time.time(),role=role,episodes=len(rows),rows=rows,new_data_sha256=binding['data_sha256'],original_data_sha256=old['data_sha256'],source=str(source),scope='All old entries, numeric tensors, perception SHA, frontend and affine/cadence/sampler equal; only cache_identity.data_sha256 rebound. Production residual_cache independently validates complete actual histories before indexing, then computes the registered new actual suffix sources.'))
 from tools.tight_finish import residual_cache
 residual_cache(root/role/'backend')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--role',choices=['A','B'],required=True);a=p.parse_args();reuse(a.root,a.role)
