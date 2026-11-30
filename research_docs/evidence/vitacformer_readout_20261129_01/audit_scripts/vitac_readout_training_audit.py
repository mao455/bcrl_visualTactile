from pathlib import Path
import json,hashlib
import numpy as np
import torch
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
r=Path('outputs/visuotactile/run/vitacformer_readout_20261129_01').resolve()
config={k:json.loads((r/k/'locked_config.json').read_text()) for k in ['first','last']}
diff={k:[config[x].get(k) for x in ['first','last']] for k in config['first'].keys()|config['last'].keys() if config['first'].get(k)!=config['last'].get(k)}
assert diff=={'decoder_readout':[0,6]},diff
rows={};receipts={}
for role in ['first','last']:
 base=r/role/'training';s=torch.load(base/'resume.pt',weights_only=False,map_location='cpu',mmap=True)
 c=torch.load(base/'epoch60.pt',weights_only=False,map_location='cpu',mmap=True)
 u=[json.loads(l) for l in (base/'updates.jsonl').read_text().splitlines()];receipts[role]=u
 assert [v['update'] for v in u]==list(range(1,28561))
 assert len(s['history'])==60 and s['updates']==28560 and c['updates']==28560
 assert all(int(v)==60 for v in s['coverage']) and len(s['coverage'])==60928
 assert s['scheduler']['last_epoch']==28560
 assert all(torch.equal(c['model'][k],v) for k,v in s['model'].items())
 assert c['config']==config[role] and c['config']['decoder_readout']==(0 if role=='first' else 6)
 assert all(v['anchors']==128 for v in u)
 assert all(sum(v['epoch']==e for v in u)==476 for e in range(1,61))
 assert all(v['teacher']==(v['epoch']<=45) for v in u)
 tails=[]
 for p in base.glob('discarded_tail_*.json'):
  d=json.loads(p.read_text());tails.append(dict(path=str(p),sha256=sha256(p),durable_updates=d['durable_updates'],discarded_updates=len(d['discarded'])))
 rows[role]=dict(epoch60_sha256=sha256(base/'epoch60.pt'),resume_sha256=sha256(base/'resume.pt'),effective_updates=28560,effective_batch=128,epochs=60,anchors_per_epoch=60928,minimum_anchor_visits=60,maximum_anchor_visits=60,teacher_steps=sum(v['teacher'] for v in u),prediction_steps=sum(not v['teacher'] for v in u),scheduler_steps=s['scheduler']['last_epoch'],validation_anchors_per_epoch=sorted({v['validation']['anchors'] for v in s['history']}),validation_modes=sorted({v['validation']['mode'] for v in s['history']}),lr_mass=json.loads((base/'lr_mass.json').read_text()),discarded_tails=tails,epoch60_deployment_validation=s['history'][-1]['validation'])
 del s,c
assert all(a['lr']==b['lr'] and a['epoch']==b['epoch'] and a['batch']==b['batch'] and a['teacher']==b['teacher'] for a,b in zip(receipts['first'],receipts['last']))
pre=json.loads((r/'common_initialization.json').read_text())
orders=[]
for ep in range(1,61):
 order=torch.randperm(60928,generator=torch.Generator().manual_seed(ep)).numpy()
 h=hashlib.sha256(order.tobytes()).hexdigest();expected=pre['orders'][ep-1]['sha256'];assert h==expected,(ep,h,expected)
 orders.append(dict(epoch=ep,sha256=h))
atomic_json(r/'training_audit.json',dict(passed=True,only_configuration_difference=diff,policies=rows,shared_initial_state_sha256=sha256(r/'initial_state.pt'),learning_rates_identical=True,all60_sample_orders_verified=True,orders=orders,limitations=['Checkpoint and receipt verification; no retrospective gradient capture invented','First-layer run includes the user-requested pause/full-state resume and 66 discarded tail steps; final successful count excludes the discarded tail']))
print(json.dumps(rows,ensure_ascii=False,indent=2))
