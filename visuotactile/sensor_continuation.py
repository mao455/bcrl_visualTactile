"""Explicit continuation of learned geometry while extending immutable training data."""
import copy,json
from pathlib import Path
import torch
from .compact import sha256
from .sensor_feedback import validate as validate_sensor
VERSION='preserve_trained_geometry_rebind_cache_v1'

def cache_rebinding(old,new):
 old=validate_sensor(old);new=validate_sensor(new)
 mutable={'cache_root','completion_sha256','normalization'}
 if {k:v for k,v in old.items() if k not in mutable}!={k:v for k,v in new.items() if k not in mutable}:
  raise ValueError('Geometry continuation cannot change estimator, semantics or affine')
 def read(p):return json.loads(Path(p).read_text())
 oldroot=Path(old['cache_root']);newroot=Path(new['cache_root'])
 for root,cfg in [(oldroot,old),(newroot,new)]:
  if sha256(root/'complete.json')!=cfg['completion_sha256']:raise ValueError('Geometry cache completion changed')
 before=read(oldroot/'registration.json');after=read(newroot/'registration.json')
 if before['validation']!=after['validation'] or not set(before['train'])<=set(after['train']):
  raise ValueError('Geometry continuation must preserve train/validation populations')
 previous={r['identity']:r for r in read(oldroot/'complete.json')['episodes']}
 current={r['identity']:r for r in read(newroot/'complete.json')['episodes']}
 for identity,row in previous.items():
  if identity not in current or any(row[k]!=current[identity][k] for k in ['source_sha256','cache_sha256']):
   raise ValueError('Prior geometry estimates changed: '+identity)
 if set(current)!=set(after['train'])|set(after['validation']):raise ValueError('Geometry cache population differs')
 return dict(version=VERSION,source_cache=str(oldroot),target_cache=str(newroot),original_estimates_preserved=len(previous),
  added_estimates=len(current)-len(previous),normalization_sha256=new['normalization_sha256'],normalization_changed=False)

def initialize_front(model,saved,config,version):
 if version!=VERSION or saved['contract']!=model.contract or saved.get('updates',0)<1:
  raise ValueError('Explicit same-contract learned geometry continuation required')
 old=saved.get('configuration',{}).get('frontend_sensor_geometry')
 if old is None or config is None:raise ValueError('Learned frontend geometry required at both endpoints')
 from .frontend_sensor import validate,install
 old=validate(old);config=validate(config)
 if {k:v for k,v in old.items() if k!='sensor'}!={k:v for k,v in config.items() if k!='sensor'}:
  raise ValueError('Planning geometry architecture changed')
 audit=cache_rebinding(old['sensor'],config['sensor']);install(model,config)
 for name,value in model.named_buffers():
  if name not in saved['ema'] or not torch.equal(value.cpu(),saved['ema'][name].cpu()):
   raise ValueError('Frontend continuation affine differs: '+name)
 model.load_state_dict(saved['ema'],strict=True)
 if not all(torch.equal(v.cpu(),saved['ema'][k].cpu()) for k,v in model.state_dict().items()):
  raise ValueError('Learned frontend parameters changed during continuation')
 return dict(audit,all_parent_tensors_exact=True,new_optimizer_updates=0,optimizer_state_restored=False)

def install_rear(model,saved,config,version):
 if version!=VERSION:raise ValueError('Explicit learned feedback geometry continuation required')
 old=saved.get('configuration',{}).get('sensor_geometry')
 if old is None or config is None:raise ValueError('Learned feedback geometry required at both endpoints')
 audit=cache_rebinding(old,config)
 from .sensor_feedback import install
 install(model,config)
 return audit
