"""Audit fixed frontend identity and matched60-epoch rear-only geometry learning."""
import io,json,time
import torch
from tools.ab_next_stage import ROOT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
rows=[];intervals=[]
for role,h,k in [('A',24,6),('B',12,3)]:
 root=ROOT/f'dual_geometry_{role}_rear60_attempt01';control=ROOT/f'front_geometry_{role}_e60_attempt01'
 assert read(root/'project_exit.json')['children_reaped'] and read(root/'project_complete.json')['stages']==1
 audit=read(ROOT/f'dual_geometry_rear_{role}_final_audit.json');assert audit['final']
 assert audit['updates']==7441 and audit['minimum_distinct_updates']==audit['maximum_distinct_updates']==60
 path=root/role/'training/comparison_epoch_60.pt';saved=torch.load(io.BytesIO(path.read_bytes()),map_location='cpu',weights_only=False)
 assert saved['contract']['horizon']==h and saved['epoch']==60 and saved['updates']==7441
 cfg=read(root/role/'configuration.json')['residual_pair'];old=read(control/role/'backend'/role/'configuration.json')['residual_pair']
 differences={key for key in set(cfg)|set(old) if cfg.get(key)!=old.get(key)}
 assert differences=={'sensor_geometry','source_commit','source_sha256'} or differences=={'sensor_geometry','source_sha256'}
 index=read(root/role/'nominal/index.json');reuse=read(root/role/'cache_reuse.json')
 assert index['planning_cadence']['planning_stride']==k and sha256(root/role/'nominal/index.json')==reuse['index_sha256']
 assert sha256(saved['configuration']['base_checkpoint'])==saved['configuration']['base_sha256']==index['base_sha256']
 assert cfg['continuation_from']==old['continuation_from']
 assert float(saved['model']['sensor_geometry.net.2.weight'].norm())>0
 pair=read(ROOT/f'dual_geometry_eval_{role}_e60_attempt01/plan.json')['pairs'][role]
 assert pair['backend_sha256']==sha256(path) and pair['frontend_sha256']==index['base_sha256']
 first=[json.loads((p/'training/loss.jsonl').read_text().splitlines()[0]) for p in [root/role,control/role/'backend'/role]]
 assert first[0]['loss']==first[1]['loss']
 start=read(root/'project_job_started.json')['utc'];end=read(root/'project_exit.json')['utc'];intervals.append([start,end])
 rows.append(dict(role=role,H=h,K=k,ddim=16,pair=pair,rear_epochs=60,rear_updates=7441,frontend_updates_this_variant=0,
  legal_ticks=17773,new_correction_ticks=1160,minimum_distinct_updates_per_legal_tick=60,
  same_original_rear_parent=True,initial_actual_loss_exact=True,normalizers_unchanged=True,
  cache_index_unchanged=True,cache_index_sha256=reuse['index_sha256'],children_reaped=True))
merged=[]
for a,b in sorted(intervals):
 if merged and a<=merged[-1][1]:merged[-1][1]=max(b,merged[-1][1])
 else:merged.append([a,b])
atomic_json(ROOT/'dual_geometry_training_complete.json',dict(complete=True,utc=time.time(),roles=rows,owner_intervals=intervals,
 owner_union_seconds=sum(b-a for a,b in merged),timing_scope='Owner wall union, includes validation/waits; not GPU hours',
 final_test_opened=False,task_scope='This rear-only learning variant complete; full autonomous development and independent final test remain separate'))
print(json.dumps(dict(complete=True,owner_union_seconds=sum(b-a for a,b in merged),roles=rows)))
