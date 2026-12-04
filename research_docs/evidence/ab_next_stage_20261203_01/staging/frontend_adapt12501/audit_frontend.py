"""Reconcile fixed eight-pass frontends with actual B2/EMA/label receipts."""
import argparse,json,math,time
from collections import Counter
from pathlib import Path
import torch
from tools.ab_next_stage import ROOT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.trajectory_training import validate_deck_receipts,validate_exposure

def audit(role):
 root=ROOT/f'frontend_adapt12501_local_{role}_e60_attempt01';reg=read(root/'registration.json');out=root/role/'training';data=read(root/role/'state_data/data.json')
 assert read(root/'project_exit.json')['children_reaped'] and read(root/'project_complete.json')['stages']==7
 selected=read(out/'deployment_selection.json');checkpoint=out/'milestone_epoch_8.pt';assert str(checkpoint)==selected['path'] and sha256(checkpoint)==selected['sha256']
 payload=torch.load(checkpoint,map_location='cpu',weights_only=False);source=torch.load(reg['source_frontend'],map_location='cpu',weights_only=False)
 assert sha256(reg['source_frontend'])==reg['source_frontend_sha256']
 done=read(out/'finished.json');config=read(out/'configuration.json');prior=read(root/role/'continuation.json')
 assert payload['contract']['horizon']==reg['H'] and payload['contract']==source['contract']
 assert payload['contract']['supervision']==('q_reached' if role=='A' else 'u_expert')
 assert config==payload['configuration'] and config['continuation']==prior
 assert config['data_sha256']==sha256(root/role/'state_data/data.json')==reg['data_sha256']
 assert config['statistics_sha256']==sha256(root/role/'state_data/statistics.pt')==prior['statistics_sha256']
 assert prior['path']==reg['source_frontend'] and prior['sha256']==reg['source_frontend_sha256']
 assert config['learning_rate']==3e-5 and not config.get('frontend_sensor_geometry')
 rows=[json.loads(x) for x in (out/'learning.jsonl').read_text().splitlines()]
 assert [row['updates'] for row in rows]==list(range(1,505));validate_deck_receipts(out,rows)
 expected={x:8 for x in data['splits']['train']};visits=Counter();anchors=slots=frames=0
 populations={x['identity']:x for x in read(ROOT/'frontend_adapt12501_prospective_population.json')['rows'] if x['role']==role}
 assert set(populations)==set(expected) and not set(expected)&set(data['splits']['validation'])
 for row in rows:
  assert row['episodes_per_epoch']==125 and row['optimizer_updates_per_epoch']==63 and 1<=row['epoch']<=8
  assert math.isfinite(row['gradient_norm']) and row['gradient_norm']>=0
  for visit in row['visits']:
   identity=visit['episode'];population=populations[identity];visits[identity]+=1
   assert visit['episode_visit']==visits[identity]
   assert visit['anchors']==population['anchors'] and visit['target_ticks']==population['valid_target_slots']
   assert visit['visual_frames']==population['actual_frames']
   assert visit['loss_weight']==1/len(row['visits'])
   anchors+=visit['anchors'];slots+=visit['target_ticks'];frames+=visit['visual_frames']
 assert dict(visits)==expected==payload['sampling_exposure']==done['sampling_exposure']
 assert payload['updates']==done['updates']==done['ema_updates']==payload['ema_optimization_step']==reg['frontend_planned_updates']==504
 assert payload['epoch']==done['epochs']==8 and payload['visits_seen']==done['visits_seen']==sum(visits.values())==1000
 assert payload['anchors_seen']==done['anchors_seen']==anchors and payload['target_ticks']==done['target_ticks']==slots
 assert payload['train_ids']==data['splits']['train'] and payload['validation_ids']==data['splits']['validation']
 validate_exposure(payload['sampling_exposure'],{i:1 for i in expected},completed_epochs=8,updates=504,visits_seen=1000)
 for name in ['robot_mean','robot_std','geometry_mean','geometry_std','action_scale','action_offset']:
  assert torch.equal(payload['model'][name],source['ema'][name]) and torch.equal(payload['ema'][name],source['ema'][name])
 assert any(not torch.equal(payload['model'][k],source['ema'][k]) for k in source['ema'])
 assert any(not torch.equal(payload['ema'][k],source['ema'][k]) for k in source['ema'])
 if role=='B':
  h=read(out/'horizon_initialization.json');assert h['all_tensors_exact'] and not h['output_truncation']
 assert not torch.cuda.is_initialized()
 result=dict(complete=True,utc=time.time(),role=role,H=reg['H'],K=reg['K'],checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint),source_frontend_sha256=reg['source_frontend_sha256'],epochs=8,optimizer_updates=504,ema_updates=504,actual_visits=1000,distinct_legal_tick_population=sum(x['distinct_covered_ticks'] for x in populations.values()),minimum_distinct_updates_per_covered_label=8,maximum_distinct_updates_per_covered_label=8,uncovered_legal_ticks=sum(x['uncovered_legal_ticks'] for x in populations.values()),target_slots=slots,anchors=anchors,visual_frames=frames,positive_gradient_updates=sum(row['gradient_norm']>0 for row in rows),statistics_exact=True,all_receipts_reconciled=True,wall_s=done['wall_seconds'],scope='Actual per-trajectory B2 visits, one EMA/optimizer step per batch; overlapping future slots are not distinct update exposures. Same125train6validation, original q_reached/u_expert semantics; frozen8 milestone, no validation selection.')
 atomic_json(ROOT/f'frontend_adapt12501_frontend_{role}_audit.json',result);print(json.dumps(result))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('role',choices=['A','B']);audit(p.parse_args().role)
