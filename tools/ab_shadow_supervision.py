"""Bind unexecuted recorded teacher suggestions to a finite matched-update rear learner."""
import argparse,time
from pathlib import Path
from tools.ab_next_stage import ROOT,read
from visuotactile.training_resources import atomic_json
from visuotactile.bounded_extension import matched_update_profile

def configure(root,role):
 from tools.ab_reinitialized_local import configure as base
 reg=read(root/'registration.json');decision=read(ROOT/'shadow_prefix_r04_learning_decision.json')
 assert decision['proceed'] and read(ROOT/'history_local_r04_audit_v1/summary.json')['complete']
 assert read(ROOT/'shadow_prefix_teacher_replay_v1.json')['complete']
 base(root,role)
 for dest in [root/role/'backend',root/role/'backend'/role]:
  for name in ['configuration.json','session.json']:
   p=dest/name;obj=read(p);v=obj['residual_pair']
   v.update(recorded_shadow_supervision=reg['recorded_shadow_supervision'],matched_update_stop=reg['matched_update_stop'],bounded_extension=matched_update_profile('backend',60),selection='Fixed matched9311 complete-group last.pt; original executed targets plus explicitly unexecuted teacher suggestions; no validation selection')
   atomic_json(p,obj)
 atomic_json(root/'shadow_supervision_ready.json',dict(utc=time.time(),matched_update_stop=reg['matched_update_stop'],executed=False))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['configure']);p.add_argument('--root',type=Path,required=True);p.add_argument('--role',choices=['A','B'],required=True);a=p.parse_args();configure(a.root,a.role)
