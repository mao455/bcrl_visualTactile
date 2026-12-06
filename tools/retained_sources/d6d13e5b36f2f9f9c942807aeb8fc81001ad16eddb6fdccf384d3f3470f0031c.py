"""Validate staged suggestions against real immutable inputs and actual execution bounds."""
import importlib.util,time,copy,json,gc
from pathlib import Path
import torch
from tools.ab_next_stage import ROOT,read
from visuotactile.compact import sha256
from visuotactile.sensor_feedback import attach_records
from visuotactile.training_resources import atomic_json
from visuotactile.models.native_dp import load_residual
from visuotactile.native_data import residual_batch
stage=ROOT/'staging/shadow_supervision';spec=importlib.util.spec_from_file_location('visuotactile.shadow_supervision',stage/'shadow_supervision.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
torch.set_num_threads(2);began=time.time();rows=[];profile=read(ROOT/'shadow_prefix_overlay_staged_v1/profile.json');manifest=read(profile['manifest'])
for role in 'AB':
 root=ROOT/f'center_local_r04_{role}_e60_attempt01';rear=root/role/'backend'/role;data=read(rear/'state_data/data.json');cfg=read(rear/'configuration.json')['residual_pair'];idx=read(rear/'nominal/index.json');records={}
 for identity in data['splits']['train']+data['splits']['validation']:
  p=rear/'nominal'/(identity+'.pt');assert sha256(p)==idx['episodes'][identity]['sha256'];records[identity]=torch.load(p,map_location='cpu',weights_only=False)
 attach_records(records,data,cfg['sensor_geometry']);before=copy.deepcopy(records);report=module.attach(records,data,profile);assert report['additional_ticks']==1360
 assert sum(int(x['supervision_mask'].sum()) for i,x in records.items() if i in data['splits']['train'])==23782
 for identity,old in before.items():
  current=records[identity];extra=current.get('shadow_supervision_mask',torch.zeros_like(old['supervision_mask']))
  assert torch.equal(current['target'][~extra],old['target'][~extra]);assert torch.equal(current['supervision_mask'],old['supervision_mask']|extra)
  for key,value in old.items():
   if isinstance(value,torch.Tensor) and key not in ('target','supervision_mask'):assert torch.equal(value,current[key]),(identity,key)
  if identity in data['splits']['validation']:assert set(current)==set(old)
 model=load_residual(torch.load(rear/'training/comparison_epoch_60.pt',map_location='cpu',weights_only=False),'cpu');maximum=0.
 with torch.no_grad():
  for identity in manifest['episodes']:
   record=records[identity];x=residual_batch([record],0,len(record['robot']),'cpu');raw,state=model(x);chain=model.compose_chain(record['base'][None],raw,record['gate'][None],record['limits'][None,None],previous=x['robot'][...,58:87]);bounds=chain['execution_bounds'];mask=record['shadow_supervision_mask'];t=record['target'][mask]
   low,high=bounds[...,0],bounds[...,1];error=float(torch.maximum((low[0,mask]-t).clamp_min(0),(t-high[0,mask]).clamp_min(0)).max()) if mask.any() else 0.;maximum=max(maximum,error)
   assert error<=1e-6
 bad=copy.deepcopy(profile);bad['manifest_sha256']='0'*64
 try:module.attach(copy.deepcopy(before),data,bad)
 except ValueError:pass
 else:raise AssertionError('Bad manifest accepted')
 try:module.attach(records,data,profile)
 except ValueError:pass
 else:raise AssertionError('Duplicate attachment accepted')
 changed=copy.deepcopy(data);identity=next(iter(manifest['episodes']));changed['splits']['train'].remove(identity);changed['splits']['validation'].append(identity)
 try:module.attach(copy.deepcopy(before),changed,profile)
 except ValueError:pass
 else:raise AssertionError('Nontraining source accepted')
 rows.append(dict(role=role,source_histories=len(records),additional_unexecuted_suggestions=1360,total_supervised_train_ticks=23782,original_executed_train_ticks=22422,validation_unchanged=True,all_inputs_nominal_and_authority_unchanged=True,existing_executed_targets_exact=True,maximum_bound_roundoff_rad=maximum,wrong_sha_duplicate_and_split_rejected=True))
 del records,before,model;gc.collect()
assert not torch.cuda.is_initialized();atomic_json(stage/'cpu_checks.json',dict(passed=True,utc=time.time(),wall_s=time.time()-began,rows=rows,formal_updates=0,new_physics=0,source_original_writes=0,scope='Staged explicit training overlay only; no inference expert; suggestions were never executed and no autonomous benefit established'))
print(json.dumps(rows))
