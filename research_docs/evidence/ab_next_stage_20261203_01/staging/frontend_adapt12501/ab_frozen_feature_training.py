"""Configure a finite whole-training comparison of frozen local inputs."""
import argparse,time
from pathlib import Path
from tools.ab_next_stage import ROOT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json

def configure(root,role):
 from tools.ab_reinitialized_local import configure as base_configure
 from visuotactile.frozen_local_feature_cache import PROFILE
 reg=read(root/'registration.json');assert reg['frozen_feature_cache']==PROFILE
 assert sha256(reg['evidence'])==reg['evidence_sha256'] and read(reg['evidence'])['proceed']
 assert read(ROOT/'sensor_takeover01_feature_gpu_gate01/result.json')['passed']
 base_configure(root,role)
 for dest in [root/role/'backend',root/role/'backend'/role]:
  for name in ['session.json','configuration.json']:
   path=dest/name;value=read(path);cfg=value['residual_pair']
   assert not any(cfg.get(k) is not None for k in ['fresh_recovery_weighting','recorded_shadow_supervision','sensor_teacher_supervision','recovery_prefix'])
   cfg.update(frozen_local_feature_cache=PROFILE,
     selection=reg.get('training_selection','Fixed comparison_epoch60; same125train6val/unitweight/commoninitialization/10852updates. Only training computation caches frozen current197inputs; deployment unchanged. FP32 grouping differences retained.'))
   atomic_json(path,value)
 atomic_json(root/'frozen_feature_configuration_ready.json',dict(utc=time.time(),profile=PROFILE,formal_updates=0,production_inference_changed=False))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['configure']);p.add_argument('--root',type=Path,required=True);p.add_argument('--role',choices=['A','B'],required=True);a=p.parse_args();configure(a.root,a.role)
