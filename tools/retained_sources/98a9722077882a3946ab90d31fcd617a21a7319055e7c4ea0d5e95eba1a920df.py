"""CPU fixed-history geometry knockout; diagnostic only, never policy selection."""
import json,time
from pathlib import Path
import torch,numpy as np
from visuotactile.models.native_dp import load_policy
from visuotactile.native_data import visual_records,Episode
from visuotactile.frontend_sensor import attach
from visuotactile.continuous_vision import encode_dense
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
R=Path('outputs/visuotactile/run/ab_next_stage_20261203_01');torch.set_num_threads(2);rows=[];began=time.time()
for role,k in [('A',6),('B',3)]:
 learning=R/f'front_geometry_{role}_e60_attempt01';front=learning/role/'training/milestone_epoch_60.pt';dr=learning/role/'state_data'
 saved=torch.load(front,map_location='cpu',weights_only=False);model=load_policy(saved,'cpu').requires_grad_(False).eval()
 data=json.loads((dr/'data.json').read_text());identity=data['splits']['train'][0]
 records=visual_records(dr,[identity],'G00',device='cpu');attach(records,data,model.frontend_geometry_profile);record=records[identity]
 n=len(record['time']);ticks=sorted(set([0,60,120,180,240,(n-1)//12*12]));ticks=[t for t in ticks if t<n]
 episode=Episode(dr,identity,'I-HistoryDP')
 with torch.no_grad():
  conditions,anchors=encode_dense(model,record,episode=episode,stop=ticks[-1]+1,selected_anchors=torch.tensor(ticks))
  embedding=model.frontend_geometry(record['sensor_geometry'][anchors])
  unconditioned=conditions-embedding
  a=torch.Generator().manual_seed(7091);b=torch.Generator().manual_seed(7091)
  original=model.predict(conditions,[a]*len(anchors),scheduler_index_mode='host')
  knockout=model.predict(unconditioned,[b]*len(anchors),scheduler_index_mode='host')
  assert torch.equal(a.get_state(),b.get_state())
  delta=original-knockout
  for i,tick in enumerate(ticks):
   rows.append(dict(role=role,identity=identity,tick=tick,frontend_sha256=sha256(front),
    geometry_embedding_l2=float(embedding[i].norm()),original_condition_l2=float(conditions[i].norm()),
    arm_plan_delta_rmse_rad=float(delta[i,:,:7].square().mean().sqrt()),hand_plan_delta_rmse_rad=float(delta[i,:,7:].square().mean().sqrt()),
    max_plan_delta_rad=float(delta[i].abs().max()),slot0_arm_delta_rad=float(delta[i,0,:7].abs().max()),
    slot0_hand_delta_rad=float(delta[i,0,7:].abs().max())))
 del model,saved,records,episode,record,conditions,embedding,original,knockout
assert not torch.cuda.is_initialized()
atomic_json(R/'front_geometry_knockout_cpu.json',dict(utc=time.time(),rows=rows,wall_s=time.time()-began,updates=0,physics_episodes=0,
 scope='Same actual training history and same noise with learned additive geometry embedding removed at frozen diffusion condition; CPU; no autonomous or causal physical outcome claim',
 actual_deployment_changed=False,final_test_opened=False))
print(json.dumps(dict(rows=rows,wall_s=time.time()-began)))
