"""Real training/validation histories: target-only change and rejection checks."""
import copy,gc,importlib.util,json,time
from pathlib import Path
import torch
from tools.ab_next_stage import ROOT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json

stage=ROOT/'staging/sensor_target_supervision.py'
spec=importlib.util.spec_from_file_location('staged_sensor_targets',stage)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
torch.set_num_threads(2);began=time.time();rows=[]
profile=read(ROOT/'sensor_aligned_targets_contract_v2/profile.json')
for role in 'AB':
 rear=ROOT/f'center_local_r04_{role}_e60_attempt01'/role/'backend'/role
 data=read(rear/'state_data/data.json');cfg=read(rear/'configuration.json')['residual_pair'];index=read(rear/'nominal/index.json');records={}
 for identity in data['splits']['train']+data['splits']['validation']:
  path=rear/'nominal'/(identity+'.pt');assert sha256(path)==index['episodes'][identity]['sha256']
  records[identity]=torch.load(path,map_location='cpu',weights_only=False)
 before=copy.deepcopy(records)
 audit=module.attach(records,data,profile,cfg['sensor_geometry'])
 assert audit['replaced_ticks']==22422
 changed=0
 for identity,old in before.items():
  current=records[identity];mask=old['supervision_mask'].bool()
  for key,value in old.items():
   if isinstance(value,torch.Tensor) and key!='target':assert torch.equal(value,current[key]),(identity,key)
  assert torch.equal(current['target'][~mask],old['target'][~mask])
  if identity in data['splits']['validation']:
   assert current.keys()==old.keys() and torch.equal(current['target'],old['target'])
  else:
   assert torch.equal(current['executed_target_retained'],old['target'])
   changed+=int((current['target'][mask]!=old['target'][mask]).any(-1).sum())
 for name,bad_records,bad_data,bad_spec,bad_sensor in [
  ('wrong_sha',before,data,dict(profile,manifest_sha256='0'*64),cfg['sensor_geometry']),
  ('duplicate',records,data,profile,cfg['sensor_geometry']),
  ('sensor_identity',before,data,profile,dict(cfg['sensor_geometry'],completion_sha256='0'*64))]:
  try:module.attach(bad_records,bad_data,bad_spec,bad_sensor)
  except ValueError:pass
  else:raise AssertionError(name+' accepted')
 changed_data=copy.deepcopy(data);identity=changed_data['splits']['train'].pop();changed_data['splits']['validation'].append(identity)
 try:module.attach(before,changed_data,profile,cfg['sensor_geometry'])
 except ValueError:pass
 else:raise AssertionError('Validation contamination accepted')
 first=next(iter(read(profile['manifest'])['episodes']));bad=dict(before);bad[first]=dict(before[first]);bad[first]['target']=bad[first]['target'].clone();bad[first]['target'][0,0]+=.001
 try:module.attach(bad,data,profile,cfg['sensor_geometry'])
 except ValueError:pass
 else:raise AssertionError('Changed original labels accepted')
 rows.append(dict(role=role,histories=len(records),replaced_training_ticks=22422,changed_ticks=changed,
  validation_unchanged=True,all_inputs_masks_nominal_and_control_authority_exact=True,
  original_targets_retained=True,wrong_sha_duplicate_sensor_split_original_label_rejected=True))
 del records,before;gc.collect()
assert not torch.cuda.is_initialized()
atomic_json(ROOT/'sensor_target_cpu_checks.json',dict(passed=True,rows=rows,utc=time.time(),wall_s=time.time()-began,
 module_sha256=sha256(stage),profile=profile,formal_updates=0,new_physics=0))
print(json.dumps(rows))
