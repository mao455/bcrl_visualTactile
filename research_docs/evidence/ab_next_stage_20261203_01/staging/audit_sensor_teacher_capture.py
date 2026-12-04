"""Audit actual sensor-conditioned expert captures; never treat suggestions as execution."""
import argparse,json,time
from pathlib import Path
import h5py,numpy as np
from tools.ab_next_stage import read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.sensor_expert_bridge import ActorBridge
from visuotactile.training_expansion import read_registry,validate_capture_binding
from visuotactile.narrow_data import record,actual_configuration_labels
from visuotactile.camera_validity import inspect_capture
from visuotactile.position_control import ExpertPositionBridge

def audit(root):
 plan=read(root/'plan.json');registry=read_registry(plan['training_expansion_registry']);rows=[];entries={}
 assert read(root/'project_exit.json')['children_reaped']
 assert read(root/'result.json')['software_complete']
 results=read(root/'results.json');assert len(results)==len(plan['specs'])
 for spec,result in zip(plan['specs'],results):
  assert spec['identity']==result['identity'] and spec['family']==result['family']
  assert result['software_complete'];p=root/spec['identity']
  if not result['legal']:
   assert result['not_started'] and not (p/'demonstration/data.h5').exists()
   rows.append(dict(identity=spec['identity'],legal=False,success=False,accepted=False));continue
  source=Path(result['dataset_capture']['path']);assert source==p/'demonstration/data.h5'
  native=registry['families'][spec['family']]
  entry=dict(path=str(source),episode=spec['identity'],length=result['steps'],family=spec['family'],split='train',source_sha256=sha256(source),seed=spec['seed'],trajectory_kind='full_expert_demonstration_v1',expert_speed=dict(ExpertPositionBridge.speed_scheme),source_identity=native['source_identity'],initial_configuration_sha256=native['configuration_sha256'],training_expansion=plan['training_expansion_registry'],teacher_observation_source='repaired_rgbd_fk_actor140_v1')
  identity,metadata,values=record(source,episode=entry['episode'],privileged=False)
  validate_capture_binding(entry,metadata);assert metadata['actor_observation_source']=='explicit_sensor_provider'
  assert metadata['expert_model_sha256']==plan['expert_sha256'] and metadata['expert_speed']==entry['expert_speed']
  for key,value in native['narrow_reset'].items():assert metadata['config']['precise_assembly' if key.startswith('hole_') else 'reset'][key]==value
  _,label_audit=actual_configuration_labels(entry)
  records=read(p/'sensor_actor_records.json');bridge=ActorBridge(read(p/'sensor_calibration.json'));errors=[]
  with h5py.File(p/'numeric.h5') as f,h5py.File(source) as capture:
   obs=f['episode/obs'];tr=f['episode/transition'];g=capture['episodes'][identity];n=len(records)
   assert n==entry['length']
   actors=tr['expert_actor_input_diagnostic'][:]
   assert np.array_equal(actors[:,:140],np.array([r['actor'] for r in records],dtype=np.float32)) and np.all(actors[:,140]==50)
   assert np.array_equal(actors,g['transition/expert_actor_input_diagnostic'][:])
   assert np.array_equal(tr['submitted_action'][:],tr['expert_shadow_command'][:])
   for key in ['target_after_rad','target_before_rad','submitted_action','expert_actor_input_diagnostic','expert_raw_mean']:
    if key in tr:assert np.array_equal(tr[key][:],g['transition/'+key][:]),key
   for tick,row in enumerate(records):
    assert row['tick']==tick
    bridge.advance(row['object_est'],row['hole_est'],tick)
    assert bridge.stage==row['stage'] and bridge.near_count==row['near_count']
    goal=bridge.goal(row['hole_est']);assert np.max(np.abs(goal-row['goal_est']))<1e-12
    rebuilt=bridge.build(obs['proprio'][tick],obs['actuator_target_rad'][tick],row['object_est'],goal)
    errors.append(float(np.abs(rebuilt-row['actor']).max()))
    assert np.allclose(row['camera_time_s'],row['control_time_s'],atol=1e-8,rtol=0)
   assert max(errors)<1e-6
  visual=inspect_capture(source);assert visual['passed'];atomic_json(p/'sensor_teacher_capture_audit.json',dict(passed=True,source_sha256=entry['source_sha256'],actual_actor_exact=True,actual_teacher_submission_exact=True,actual_issued_targets_and_reached_labels=True,actor_rebuild_max_abs=max(errors),labels=label_audit,visual=visual))
  accepted=bool(result['success'])
  if accepted:entries[identity]=entry
  rows.append(dict(identity=identity,legal=True,success=accepted,accepted=accepted,steps=entry['length'],source_sha256=entry['source_sha256']))
 atomic_json(root/'sensor_teacher_entries.json',entries)
 report=dict(complete=True,utc=time.time(),rows=rows,opportunities=len(rows),accepted=len(entries),accepted_ticks=sum(e['length'] for e in entries.values()),scope='Actual executed sensor-conditioned expert demonstrations; no A/B autonomous performance claim; failures and collision rejects retained without physical retry')
 atomic_json(root/'sensor_teacher_admission.json',report);return report
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();print(json.dumps(audit(a.root.resolve())))
