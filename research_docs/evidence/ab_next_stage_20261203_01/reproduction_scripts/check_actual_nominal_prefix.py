"""Actual-model CPU replay against frozen completed GPU caches, first13 real observations."""
import json,time,copy,importlib.util,sys
from pathlib import Path
from contextlib import nullcontext
from types import SimpleNamespace
import torch
from visuotactile.models.native_dp import load_policy
from visuotactile.native_data import visual_records,cache_residual_episode
from visuotactile.frontend_sensor import attach
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
R=Path('outputs/visuotactile/run/ab_next_stage_20261203_01').resolve();torch.set_num_threads(2);began=time.time();rows=[]
for role,k in [('A',6),('B',3)]:
 learning=R/f'front_geometry_{role}_e60_attempt01';root=learning/role/'backend';dr=root/'state_data'
 assert json.loads((root/'cache_complete.json').read_text())['complete']
 index=json.loads((root/role/'nominal/index.json').read_text());data=json.loads((dr/'data.json').read_text());identity=data['splits']['train'][0]
 front=learning/role/'training/milestone_epoch_60.pt';assert sha256(front)==index['base_sha256']
 model=load_policy(torch.load(front,map_location='cpu',weights_only=False),'cpu').requires_grad_(False).eval()
 records=visual_records(dr,[identity],'G00',device='cpu');attach(records,data,model.frontend_geometry_profile);record=records[identity]
 full=torch.load(root/role/'nominal'/(identity+'.pt'),map_location='cpu',weights_only=False)
 assert sha256(root/role/'nominal'/(identity+'.pt'))==index['episodes'][identity]['sha256']
 prefix=dict(record)
 for key in ['robot','time','command','expert_command','clean_sample','supervision_mask','control_segment','sensor_geometry']:
  if key in prefix:prefix[key]=prefix[key][:13]
 actual=cache_residual_episode(model,prefix,data['entries'][identity],SimpleNamespace(block=nullcontext),
   cache_identity=full['cache_identity'],transfer_mode='episode',scheduler_index_mode='host',planning_cadence=index['planning_cadence'])
 errors={key:float((actual[key]-full[key][:13]).abs().max()) for key in ['plans','base','visual','robot','target','previous_nominal']}
 exact={key:torch.equal(actual[key],full[key][:13]) for key in ['plan_cursor','plan_valid','previous_nominal_valid']}
 passed=all(exact.values()) and all(errors[key]<=2e-5 for key in ['plans','base','visual','robot','target','previous_nominal'])
 rows.append(dict(role=role,H=model.horizon,K=k,identity=identity,frames=13,frontend_sha256=sha256(front),
  cache_sha256=index['episodes'][identity]['sha256'],maximum_absolute_error=errors,exact=exact,passed=passed,
  tolerance=2e-5,scope='Actual CPU complete-prefix replay compared with completed production GPU cache; geometry active in the actual frontend'))
 del model,records,full,actual,record,prefix
assert not torch.cuda.is_initialized()
atomic_json(R/'front_geometry_nominal_prefix_gate.json',dict(utc=time.time(),rows=rows,passed=all(x['passed'] for x in rows),
 physics_episodes=0,training_updates=0,source_or_cache_changed=False,wall_s=time.time()-began))
print(json.dumps(rows));assert all(x['passed'] for x in rows)
