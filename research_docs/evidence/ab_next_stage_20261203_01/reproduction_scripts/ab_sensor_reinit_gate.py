"""Actual complete GPU controller parity on real training histories, no physics."""
import copy,gc,json,time,sys
from pathlib import Path
from types import SimpleNamespace
import torch,numpy as np
from tools.ab_next_stage import ROOT,read
from tools.tight_fresh_forensics_gate import load_source,controller_state,compare
from visuotactile.gpu_batch_controller import GPUBatchedResidualController
from visuotactile.models.native_vision import NativeDinoSpatial
from visuotactile.sensor_reuse import configure,VERSION
from visuotactile.sensor_runtime import install_controller,VERSION as RUNTIME_VERSION
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.state_resources import lease_for
from visuotactile.precision import state_fp32

def run(output):
 state_fp32();torch.set_num_threads(2);lease=lease_for(output);reg=read(output/'registration.json');rows=[]
 for role,k in [('A',6),('B',3)]:
  root=ROOT/f'correction_r02_{role}_e60_attempt01';path=root/role/'backend'/role/'training/comparison_epoch_60.pt'
  assert read(root/'project_exit.json')['children_reaped'] and sha256(path)==reg['backend_sha256'][role]
  saved=torch.load(path,map_location='cpu',weights_only=False);data=read(root/role/'state_data/data.json')
  identities=['layout10_train_28817028','layout10_train_28817000'];assert set(identities)<=set(data['splits']['train'])
  loaded=[load_source(data['entries'][i],i,135) for i in identities]
  expected=[np.load(ROOT/'sensor_geometry_reinitialize_v1'/(i+'.npz'))['condition'][:135].copy() for i in identities]
  metadata=copy.deepcopy(loaded[0][0]);metadata['joint_limits_rad']=[x[0]['joint_limits_rad'][0] for x in loaded]
  for view in range(3):
   for key in ['pos_env','quat_ros_wxyz','intrinsics']:
    metadata['cameras'][view][key]=[copy.deepcopy(x[0]['cameras'][view][key][0]) for x in loaded]
  metadata['execution_adapter']=saved['configuration']['execution_adapter']
  with lease.block():
   dino=NativeDinoSpatial().cuda().eval()
   baseline=GPUBatchedResidualController(saved,metadata,dino,2,neural_batch=True,scheduler_index_mode='host',vision_microbatch=2,planning_stride=k)
   reused=GPUBatchedResidualController(saved,metadata,dino,2,neural_batch=True,scheduler_index_mode='host',vision_microbatch=2,planning_stride=k)
   receipt=[]
   for c in [baseline,reused]:
    wrapper=SimpleNamespace(models={role:c})
    reuse_receipt=configure(wrapper,{role:saved},{role:dict(version=VERSION,frontend_sha256=saved['configuration']['base_sha256'])})
    gate=ROOT/'staging/reinit_shared/gate.json'
    variant=dict(version=RUNTIME_VERSION,frontend_sha256=saved['configuration']['base_sha256'],extension=read(ROOT/'sensor_geometry_reinitialize_v1/registration.json')['estimator_extension'],gate=str(gate),gate_sha256=sha256(gate))
    receipt.append(dict(reuse=reuse_receipt,runtime=install_controller(wrapper,{role:saved},{role:variant})))
  maximum=0.;elapsed={'baseline':[],'reuse':[]};states_exact=True
  for tick in range(135):
   samples=[x[1][tick] for x in loaded]
   packet={key:torch.cat([s[0][key] for s in samples]) for key in samples[0][0]}
   packet['depth_m']=packet['image'][:,:,3:4].clone()
   diagnostic={key:torch.cat([s[1][key] for s in samples]) for key in samples[0][1]}
   target=torch.cat([s[2] for s in samples]);commands={}
   with lease.block():
    for name,c in ([('baseline',baseline),('reuse',reused)] if tick%2==0 else [('reuse',reused),('baseline',baseline)]):
     torch.cuda.synchronize();began=time.perf_counter();commands[name]=c.act(packet,diagnostic,[True,True]);torch.cuda.synchronize()
     elapsed[name].append(time.perf_counter()-began)
    error=float((commands['baseline']-commands['reuse']).abs().max());maximum=max(maximum,error)
    checks=[compare('complete_controller',controller_state(a),controller_state(b)) for a,b in zip(baseline.lanes,reused.lanes)]
    exact=all(x['bitwise_equal'] for x in checks);states_exact&=exact
    if not exact:
     atomic_json(output/'failure.json',dict(role=role,tick=tick,checks=checks));raise AssertionError('Complete controller state parity failed')
    assert error==0. and torch.isfinite(commands['reuse']).all()
    for c in [baseline,reused]:
     for lane_index,lane in enumerate(c.lanes):
      assert lane.sensor_geometry is lane.base.frontend_sensor
      actual=np.asarray(lane.sensor_geometry.records[-1]['condition'],dtype=np.float32)
      assert np.array_equal(actual,expected[lane_index][tick]),(role,lane_index,tick)

    for c in [baseline,reused]:
     for lane in range(2):c.lanes[lane].base.command=target[lane:lane+1].to(c.device).clone()
     c.observe_execution(dict(position_requested_rad=target,position_applied_rad=target,episode_id=packet['episode_id'],step_id=packet['step_id']),[True,True])
   atomic_json(output/'progress.json',dict(role=role,tick=tick,maximum_error=maximum))
  assert any(x['accepted'] for x in reused.lanes[0].sensor_geometry.tracker.reinitializations)
  rows.append(dict(role=role,H=saved['contract']['horizon'],K=k,ticks=135,lanes=2,backend_sha256=sha256(path),
   maximum_command_error=maximum,complete_controller_state_exact=states_exact,
   reuse_counts=[c.sensor_geometry_reuse_count for c in reused.lanes],configuration_receipt=receipt,
   reinitializations=[c.sensor_geometry.tracker.reinitializations for c in reused.lanes],expected_conditions_exact=True,
   observed_call_seconds=elapsed,sources=[x[2] for x in loaded]))
  del baseline,reused,dino,saved,loaded,samples,commands,packet,diagnostic,target;gc.collect();torch.cuda.empty_cache()
 atomic_json(output/'result.json',dict(passed=True,rows=rows,physics_episodes=0,training_updates=0,
  scope='Repeated complete GPU controller on two135-frame real training histories per role, including actual sensor reacquisition; outputs, recurrent states, plans and RNG exact between repeats; sensor conditions match independent offline reconstruction. Teacher-forced recorded actions only; no autonomous improvement or full physical-loop timing claim.'))
 print(json.dumps(dict(passed=True,roles=[x['role'] for x in rows])))
if __name__=='__main__':run(Path(sys.argv[1]).resolve())
