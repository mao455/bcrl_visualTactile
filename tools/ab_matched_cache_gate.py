"""Actual CUDA complete-history cache parity and bounded throughput comparison."""
import gc,json,sys,time
from pathlib import Path
import torch
from tools.ab_next_stage import ROOT,read
from visuotactile.models.native_dp import load_policy
from visuotactile.native_data import visual_records,cache_residual_episode
from visuotactile.frontend_sensor import attach
from visuotactile.offline_planning import matched_profile
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.state_resources import lease_for
from visuotactile.precision import state_fp32

def run(output):
 state_fp32();torch.set_num_threads(2);lease=lease_for(output);reg=read(output/'registration.json');rows=[]
 for role,k in [('A',6),('B',3)]:
  learning=ROOT/f'front_geometry_{role}_e60_attempt01';cache_root=learning/role/'backend';dr=cache_root/'state_data'
  assert read(learning/'project_exit.json')['children_reaped']
  index=read(cache_root/role/'nominal/index.json');data=read(dr/'data.json');identity=data['splits']['train'][0]
  front=learning/role/'training/milestone_epoch_60.pt'
  assert sha256(front)==index['base_sha256']==reg['frontend_sha256'][role]
  with lease.block():
   model=load_policy(torch.load(front,map_location='cpu',weights_only=False),'cuda:0').requires_grad_(False).eval()
   records=visual_records(dr,[identity],'G00',device='cpu');attach(records,data,model.frontend_geometry_profile);record=records[identity]
   full=torch.load(cache_root/role/'nominal'/(identity+'.pt'),map_location='cpu',weights_only=False)
  for ordinal,mode in enumerate(['serial','batch16','batch16','serial']):
   config=None if mode=='serial' else matched_profile(16,model.horizon,k)
   torch.cuda.synchronize();began=time.perf_counter()
   actual=cache_residual_episode(model,record,data['entries'][identity],lease,cache_identity=full['cache_identity'],
       transfer_mode='episode',scheduler_index_mode='host',planning_cadence=index['planning_cadence'],offline_planning_profile=config)
   torch.cuda.synchronize();wall=time.perf_counter()-began
   errors={key:float((actual[key]-full[key]).abs().max()) for key in ['plans','base','visual','robot','target','previous_nominal']}
   exact={key:torch.equal(actual[key],full[key]) for key in ['plan_cursor','plan_valid','previous_nominal_valid','supervision_mask','control_segment'] if key in full}
   passed=all(exact.values()) and all(x<=reg['maximum_absolute_error'] for x in errors.values())
   row=dict(role=role,H=model.horizon,K=k,identity=identity,frames=len(record['time']),ordinal=ordinal,mode=mode,
       wall_s=wall,maximum_absolute_error=errors,exact=exact,passed=passed,frontend_sha256=sha256(front),cache_sha256=index['episodes'][identity]['sha256'])
   rows.append(row);atomic_json(output/'progress.json',dict(rows=rows));print(json.dumps(row),flush=True)
   assert passed
   del actual
  del model,records,record,full;gc.collect();torch.cuda.empty_cache()
 atomic_json(output/'result.json',dict(passed=all(x['passed'] for x in rows),rows=rows,training_updates=0,physics_episodes=0,
  original_cache_changed=False,scope='Same CUDA device and per-row draw sequence; complete real history; serial/batch/batch/serial. Local two-history cache throughput only, not full learning or online latency.'))
if __name__=='__main__':run(Path(sys.argv[1]).resolve())
