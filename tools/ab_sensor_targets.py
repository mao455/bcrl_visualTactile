"""Bind explicitly unexecuted sensor-conditioned targets to rear training."""
import argparse,time
from pathlib import Path
from tools.ab_next_stage import ROOT,read
from visuotactile.training_resources import atomic_json
def configure(root,role):
 from tools.ab_reinitialized_local import configure as base
 reg=read(root/'registration.json');decision=read(ROOT/'sensor_target_r04_learning_decision.json')
 assert decision['proceed'] and read(ROOT/'fresh_development16_20261204_01/audit_v1/summary.json')['complete']
 base(root,role)
 for dest in [root/role/'backend',root/role/'backend'/role]:
  for name in ['configuration.json','session.json']:
   p=dest/name;obj=read(p);v=obj['residual_pair']
   v.update(sensor_teacher_supervision=reg['sensor_teacher_supervision'],selection='Fixed comparison_epoch_60.pt; same mask and updates as center control; unexecuted sensor-conditioned teacher targets')
   atomic_json(p,obj)
 atomic_json(root/'sensor_teacher_ready.json',dict(utc=time.time(),executed=False,profile=reg['sensor_teacher_supervision']))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['configure']);p.add_argument('--root',type=Path,required=True);p.add_argument('--role',choices=['A','B'],required=True);a=p.parse_args();configure(a.root,a.role)
