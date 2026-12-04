"""Read existing matched plans against each frontend's actual semantic labels.

A q_reached and B executed-target errors are different tasks, not an A/B score.
No new prediction, cache rewrite, optimizer step or physics is performed.
"""
import json,time
from pathlib import Path
import numpy as np,torch
from tools.ab_next_stage import ROOT,read
from visuotactile.compact import sha256
from visuotactile.sensor_feedback import attach_records
from visuotactile.local_feedback_adapter import measured_gate,CENTER_PROFILE
from visuotactile.training_resources import atomic_json
started=time.time();rows=[];bindings=[]
for role in 'AB':
 root=ROOT/f'sensor_takeover01_local_{role}_e60_attempt01';rear=root/role/'backend'/role
 cfg=read(rear/'configuration.json')['residual_pair'];data=read(rear/'state_data/data.json');index=read(rear/'nominal/index.json')
 raw_path=rear/'state_data/numeric.pt';raw=torch.load(raw_path,map_location='cpu',weights_only=False)
 assert raw['data_sha256']==sha256(rear/'state_data/data.json')
 bindings.append(dict(role=role,numeric_sha256=sha256(raw_path),nominal_index_sha256=sha256(rear/'nominal/index.json'),frontend_sha256=index['base_sha256']))
 new=set(data['aggregation']['new_training_ids']);validation=set(data['splits']['validation'])
 for identity in data['splits']['train']+data['splits']['validation']:
  path=rear/'nominal'/(identity+'.pt');assert sha256(path)==index['episodes'][identity]['sha256']
  record=torch.load(path,map_location='cpu',weights_only=False);source=raw['records'][identity]
  assert torch.equal(source['robot'],record['robot']) and torch.equal(source['supervision_mask'],record['supervision_mask'])
  # Stored plans are already shifted to the current remaining-plan origin.
  assert torch.equal(record['base'],record['plans'][:,0])
  attach_records({identity:record},data,cfg['sensor_geometry'])
  target=source['q_reached'] if role=='A' else source['u_expert'];nominal=record['base'];legal=record['supervision_mask']
  # Persistence is a descriptive one-step reference; it is not a controller proposal.
  persistence=record['robot'][:,:29] if role=='A' else record['robot'][:,58:87]
  split='validation6' if identity in validation else 'new_actual_suffix7' if identity in new else 'old_train118'
  positive=measured_gate(record['sensor_geometry'],CENTER_PROFILE)>0
  for region,mask in [('all_legal',legal),('center_positive',legal&positive),('center_zero',legal&~positive)]:
   if not mask.any():continue
   e=(nominal-target)[mask];p=(persistence-target)[mask]
   rows.append(dict(role=role,identity=identity,split=split,region=region,ticks=int(mask.sum()),target='q_reached[t]=q[t+1]' if role=='A' else 'u_expert[t] actual executed absolute target',
    nominal_arm_mse_rad2=float(e[:,:7].square().mean()),nominal_hand_mse_rad2=float(e[:,7:].square().mean()),
    persistence_arm_mse_rad2=float(p[:,:7].square().mean()),persistence_hand_mse_rad2=float(p[:,7:].square().mean())))
summary=[]
keys=['role','split','region'];metrics=['nominal_arm_mse_rad2','nominal_hand_mse_rad2','persistence_arm_mse_rad2','persistence_hand_mse_rad2']
for key in sorted({tuple(r[k] for k in keys) for r in rows}):
 selected=[r for r in rows if tuple(r[k] for k in keys)==key];n=sum(r['ticks'] for r in selected)
 summary.append(dict(zip(keys,key),ticks=n,**{k:sum(r[k]*r['ticks'] for r in selected)/n for k in metrics}))
assert not torch.cuda.is_initialized()
atomic_json(ROOT/'sensor_suffix_weight01_frontend_conditioned_error.json',dict(complete=True,utc=time.time(),wall_s=time.time()-started,rows=rows,summary=summary,bindings=bindings,new_cache_predictions=0,formal_updates=0,physics=0,
 scope='Existing nominal at actual H/K cursor on complete recorded teacher-forced input histories. A and B labels differ; one-step persistence is not task success or a policy. Conditional prediction error cannot prove the planner causes closed-loop failure. No sealed test.'))
print(json.dumps(summary))
