"""Explicit loss weighting for the seven executed sensor-teacher suffix sources."""
import argparse, time
from pathlib import Path
from tools.ab_next_stage import ROOT, read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json

def configure(root, role):
 from tools.ab_reinitialized_local import configure as base_configure
 from visuotactile.fresh_recovery import fresh_recovery_weighting_config, SENSOR_SUFFIX_WEIGHTING_VERSION
 from visuotactile.sensor_takeover_data_contract import FRESH_SENSOR_TAKEOVER_AGGREGATE_CONTRACT
 reg=read(root/'registration.json');decision=Path(reg['evidence'])
 assert sha256(decision)==reg['evidence_sha256'] and read(decision)['proceed']
 contract=fresh_recovery_weighting_config(reg['actual_suffix_weighting'])
 assert contract['version']==SENSOR_SUFFIX_WEIGHTING_VERSION
 summary=read(ROOT/'sensor_takeover01_local_audit_v1/summary.json')
 assert summary['complete'] and summary['all_attempts_reaped']
 base_configure(root,role)
 for destination in [root/role/'backend',root/role/'backend'/role]:
  for name in ['configuration.json','session.json']:
   path=destination/name;value=read(path);v=value['residual_pair']
   assert v['fresh_data_contract']==FRESH_SENSOR_TAKEOVER_AGGREGATE_CONTRACT
   assert v.get('fresh_recovery_weighting') is None
   v.update(fresh_recovery_weighting=contract,
     selection='Fixed comparison_epoch_60.pt; same125train6val,10852updates,4xlossweight only on exact seven executed sensor-teacher suffixes, original affines/core/front frozen')
   atomic_json(path,value)
 atomic_json(root/'actual_suffix_weighting_ready.json',dict(utc=time.time(),contract=contract,formal_updates=0,
  changes='Loss weight only. Sources, labels, masks, sampling, denominator, initial model, epochs and deployment unchanged.'))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['configure']);p.add_argument('--root',type=Path,required=True);p.add_argument('--role',choices=['A','B'],required=True);a=p.parse_args();configure(a.root,a.role)
