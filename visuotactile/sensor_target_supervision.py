"""Explicit unexecuted sensor-conditioned teacher targets for rear training.

Only the registered training target tensor changes in memory. The original
executed target, masks, observations, validation and immutable caches remain.
No teacher module or hidden state is attached to the deployed student.
"""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
from visuotactile.compact import sha256

VERSION='sensor_conditioned_training_teacher_targets_v1'

def tensor_digest(value):
 value=value.detach().cpu().contiguous()
 return hashlib.sha256(str(value.dtype).encode()+repr(list(value.shape)).encode()+value.numpy().tobytes()).hexdigest()

def attach(records,data,spec,sensor_profile):
 if not isinstance(spec,dict) or set(spec)!={'version','manifest','manifest_sha256'} or spec['version']!=VERSION:
  raise ValueError('Explicit sensor-conditioned unexecuted target identity required')
 path=Path(spec['manifest'])
 if not path.is_absolute() or sha256(path)!=spec['manifest_sha256']:
  raise ValueError('Sensor-conditioned target manifest changed')
 manifest=json.loads(path.read_text())
 if (manifest.get('version')!=VERSION or manifest.get('scope')!='rear_training_only' or manifest.get('executed') is not False
     or manifest.get('additional_supervised_ticks')!=0 or manifest.get('validation_labels_replaced')!=0):
  raise ValueError('Only explicitly unexecuted rear-only replacement on original training mask is allowed')
 if set(manifest['episodes'])!=set(data['splits']['train']) or set(data['splits']['validation'])&set(manifest['episodes']):
  raise ValueError('All and only registered training sources must be attached')
 if manifest['sensor_profile']!=sensor_profile or manifest['geometry_complete_sha256']!=sensor_profile['completion_sha256']:
  raise ValueError('Teacher and student measured-sensor identity differs')
 rows=[]
 for identity,entry in manifest['episodes'].items():
  source=data['entries'][identity]
  if source['split']!='train' or source['source_sha256']!=entry['demonstration_sha256'] or sha256(source['path'])!=entry['demonstration_sha256']:
   raise ValueError('Training source changed')
  if sha256(entry['numeric'])!=entry['numeric_sha256'] or sha256(entry['payload'])!=entry['payload_sha256']:
   raise ValueError('Recorded authority or sensor-target payload changed')
  record=records[identity]
  if 'sensor_teacher_supervision_mask' in record or 'shadow_supervision_mask' in record:
   raise ValueError('Duplicate or mixed unexecuted-supervision attachments')
  if tensor_digest(record['target'])!=entry['original_target_tensor_sha256']:
   raise ValueError('Original executed target history differs')
  with np.load(entry['payload'],allow_pickle=False) as f:
   if set(f.files)!={'suggestion_target','executed_mask','previous_target','sensor_teacher_clipped_mu'}:
    raise ValueError('Unexpected sensor-target payload fields')
   values={key:torch.from_numpy(f[key].copy()) for key in f.files}
  target=values['suggestion_target'];mask=values['executed_mask'];old=record['supervision_mask'].bool()
  if target.shape!=record['target'].shape or target.dtype!=record['target'].dtype or not torch.isfinite(target).all():
   raise ValueError('Invalid suggested target shape, dtype or values')
  if mask.dtype!=torch.bool or mask.shape!=old.shape or not torch.equal(mask,old):
   raise ValueError('Original supervision mask must remain exactly unchanged')
  if not torch.equal(record['robot'][:,58:87],values['previous_target']):
   raise ValueError('Sensor target uses a different previous actuator target')
  mu=values['sensor_teacher_clipped_mu']
  if mu.shape!=target.shape or not torch.isfinite(mu).all() or (mu.abs()>1).any():
   raise ValueError('Invalid clipped teacher suggestion')
  from visuotactile.position_control import REACHABLE_POSITION_EXECUTION
  from visuotactile.execution_learning import ideal_execution_bounds
  bounds=ideal_execution_bounds(record['robot'][:,58:87],record['limits'],REACHABLE_POSITION_EXECUTION)
  violation=torch.maximum(bounds[...,0]-target,target-bounds[...,1]).clamp_min(0)
  if float(violation.max())>1e-6:raise ValueError('Suggestion outside original reachable action set')
  if int(mask.sum())!=entry['replaced_supervised_ticks']:raise ValueError('Replacement population differs')
  record['executed_target_retained']=record['target'].clone()
  record['sensor_teacher_supervision_mask']=mask.clone()
  record['target']=torch.where(mask[:,None],target,record['target'])
  rows.append(dict(identity=identity,unexecuted_suggestion_ticks=int(mask.sum()),
    original_target_tensor_sha256=entry['original_target_tensor_sha256'],payload_sha256=entry['payload_sha256'],
    maximum_bounds_roundoff_rad=float(violation.max())))
 total=sum(r['unexecuted_suggestion_ticks'] for r in rows)
 if total!=manifest['replaced_supervised_ticks']:raise ValueError('Total unexecuted suggestion population differs')
 return dict(version=VERSION,manifest_sha256=spec['manifest_sha256'],rows=rows,replaced_ticks=total,
  executed=False,validation_unchanged=True,original_mask_unchanged=True,original_executed_targets_retained=True,
  scope='Only training targets replaced in memory; current sensor teacher mean without random action delay; no expert/truth/hidden state at deployment')
