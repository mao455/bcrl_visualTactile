"""Explicit offline teacher-suggestion supervision on recorded student prefixes.

This is not executed-expert supervision. It adds no input to inference and never
rewrites original datasets, masks, or immutable nominal payloads.
"""
import copy,json
from pathlib import Path
import numpy as np
import torch
from .compact import sha256

VERSION='recorded_training_prefix_teacher_suggestions_v1'

def attach(records,data,spec):
 if not isinstance(spec,dict) or spec.get('version')!=VERSION or set(spec)!={'version','manifest','manifest_sha256'}:
  raise ValueError('Explicit recorded teacher-suggestion attachment required')
 path=Path(spec['manifest'])
 if not path.is_absolute() or sha256(path)!=spec['manifest_sha256']:raise ValueError('Teacher-suggestion manifest changed')
 manifest=json.loads(path.read_text())
 if manifest.get('version')!=VERSION or manifest.get('scope')!='rear_training_only' or manifest.get('executed') is not False:
  raise ValueError('Suggestions must be identified as unexecuted rear-only supervision')
 if not set(manifest['episodes'])<=set(data['splits']['train']):raise ValueError('Suggestions outside registered training split')
 from .local_feedback_adapter import measured_gate,CENTER_PROFILE
 rows=[]
 for identity,entry in manifest['episodes'].items():
  if identity not in records:raise ValueError('Missing complete training history')
  source=data['entries'][identity]
  if source['source_sha256']!=entry['demonstration_sha256'] or sha256(source['path'])!=entry['demonstration_sha256']:
   raise ValueError('Recorded history changed')
  numeric=Path(entry['numeric'])
  if sha256(numeric)!=entry['numeric_sha256']:raise ValueError('Recorded suggestion authority changed')
  payload=Path(entry['payload'])
  if sha256(payload)!=entry['payload_sha256']:raise ValueError('Recorded suggestion payload changed')
  record=records[identity]
  if 'shadow_supervision_mask' in record:raise ValueError('Duplicate suggestion attachment')
  with np.load(payload,allow_pickle=False) as f:
   expected={'suggestion_target','additional_mask','executed_mask','previous_target','control_source'}
   if set(f.files)!=expected:raise ValueError('Unexpected suggestion payload')
   values={k:torch.from_numpy(f[k].copy()) for k in f.files}
  target=values['suggestion_target'];mask=values['additional_mask'];old=record['supervision_mask'].bool()
  if target.shape!=record['target'].shape or mask.shape!=old.shape or mask.dtype!=torch.bool or not torch.isfinite(target).all():raise ValueError('Invalid suggestion shape')
  if not torch.equal(old,values['executed_mask']) or (mask&old).any():raise ValueError('Executed and suggested labels must remain disjoint')
  if not torch.equal(record['robot'][:,58:87],values['previous_target']):raise ValueError('Previous target/time alignment differs')
  if not torch.equal(record['target'][old],target[old]):raise ValueError('Executed suffix authority differs')
  eligibility=(values['control_source']==0)&(measured_gate(record['sensor_geometry'],CENTER_PROFILE)>0)
  if not torch.equal(mask,eligibility) or int(mask.sum())!=entry['additional_ticks']:raise ValueError('Registered reliable-prefix population differs')
  record['executed_supervision_mask']=old.clone();record['shadow_supervision_mask']=mask.clone()
  record['target']=torch.where(mask[:,None],target,record['target']);record['supervision_mask']=old|mask
  rows.append(dict(identity=identity,executed_ticks=int(old.sum()),suggestion_ticks=int(mask.sum()),payload_sha256=entry['payload_sha256']))
 return dict(version=VERSION,manifest_sha256=spec['manifest_sha256'],rows=rows,additional_ticks=sum(x['suggestion_ticks'] for x in rows),executed=False,scope='Only training target/mask overlay; original source/cache intact; inference receives no teacher or truth')
