"""Read-only real125 source mask/weight check; no optimizer or GPU use."""
import copy, importlib.util, time
import torch
from tools.ab_next_stage import ROOT, read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.anchor_sampling import residual_recovery_weights
stage=ROOT/'staging/sensor_suffix_weight01'
spec=importlib.util.spec_from_file_location('visuotactile._staged_sensor_suffix',stage/'fresh_recovery.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
rear=ROOT/'sensor_takeover01_local_A_e60_attempt01/A/backend/A'
data=read(rear/'state_data/data.json');index=read(rear/'nominal/index.json');records={}
for identity in data['splits']['train']+data['splits']['validation']:
 path=rear/'nominal'/(identity+'.pt');assert sha256(path)==index['episodes'][identity]['sha256']
 records[identity]=torch.load(path,map_location='cpu',weights_only=False)
config=torch.load(rear/'training/comparison_epoch_60.pt',map_location='cpu',weights_only=False)['configuration']
config['fresh_recovery_weighting']=dict(version=module.SENSOR_SUFFIX_WEIGHTING_VERSION,backend_weight=4.,source_sha256={i:data['entries'][i]['source_sha256'] for i in data['aggregation']['new_training_ids']})
contract,masks,population=module.fresh_recovery_plan(data,config,records)
assert len(masks)==125 and not set(masks)&set(data['splits']['validation'])
new=set(data['aggregation']['new_training_ids']);old=set(data['aggregation']['original_training_ids']);rows=[]
for identity,mask in masks.items():
 record=records[identity];legal=record['supervision_mask'].bool()
 weights,weighted=residual_recovery_weights([mask],0,len(mask),legal[None],4.)
 assert torch.equal(weighted[0],mask)
 assert not weights[~legal[None]].any()
 if identity in new:
  assert torch.equal(mask,legal) and (weights[legal[None]]==4).all()
 else:assert identity in old and not mask.any() and (weights[legal[None]]==1).all()
 rows.append(dict(identity=identity,legal_ticks=int(legal.sum()),weighted_ticks=int(mask.sum()),loss_weight_mass=float(weights.sum())))
assert population['supervised_ticks']==26165 and population['weighted_actual_source_supervised_ticks']==1182
assert population['loss_weight_mass']==29711
failures=[]
for mutation in ['missing_source','wrong_sha','validation','overlay','wrong_architecture','strata','missing_mask','weight_nan']:
 cfg=copy.deepcopy(config);rr=dict(records)
 if mutation=='missing_source':cfg['fresh_recovery_weighting']['source_sha256'].pop(next(iter(new)))
 elif mutation=='wrong_sha':cfg['fresh_recovery_weighting']['source_sha256'][next(iter(new))]='0'*64
 elif mutation=='validation':cfg['fresh_recovery_weighting']['source_sha256'][data['splits']['validation'][0]]='0'*64
 elif mutation=='overlay':cfg['sensor_teacher_supervision']={}
 elif mutation=='wrong_architecture':cfg['local_feedback_adapter']={}
 elif mutation=='strata':cfg['sampling_strata']={}
 elif mutation=='missing_mask':
  identity=next(iter(new));rr[identity]=dict(records[identity]);rr[identity].pop('supervision_mask')
 elif mutation=='weight_nan':cfg['fresh_recovery_weighting']['backend_weight']=float('nan')
 try:module.fresh_recovery_plan(data,cfg,rr)
 except (ValueError,KeyError) as e:failures.append(dict(mutation=mutation,rejected=str(e)))
 else:raise AssertionError(mutation)
assert module.fresh_recovery_plan({}, {}, {})==(None,{},None)
assert not torch.cuda.is_initialized()
atomic_json(stage/'actual_check.json',dict(passed=True,utc=time.time(),population=population,rows=rows,rejected=failures,formal_updates=0,physics=0,installed=False,selected=False,scope='Staged option only, not a learning decision or autonomous outcome'))
print(population,flush=True)
