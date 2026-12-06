"""One immutable actual-execution data extension, with independent causal sensor replay."""
import argparse,importlib.util,json,shutil,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import h5py,numpy as np,torch
from tools.ab_next_stage import ROOT,PROJECT,SOURCE,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.training_expansion import registry_binding
from visuotactile.sensor_feedback import OnlineGeometry,profile
COLLECTION=ROOT/'sensor_takeover01_attempt01'
PREVIOUS=ROOT/'sensor_teacher_round01_attempt01/learning_data_attempt01'
DATA=COLLECTION/'learning_data_attempt01'
OLD_GEOMETRY=ROOT/'sensor_geometry_sensor_teacher01_v1'
GEOMETRY=ROOT/'sensor_geometry_sensor_takeover01_v1'
BUILDER=ROOT/'staging/sensor_takeover01/data_builder.py'

def closed_entries():
 audit=read(COLLECTION/'summary.json');assert audit['complete'] and audit['all_attempts_reaped']
 entries=read(COLLECTION/'correction_entries.json');assert entries and len(entries)==audit['admitted_corrections']
 receipts=[]
 for row in audit['rows']:
  if not row['accepted_for_training']:continue
  entry=entries[row['identity']];path=Path(row['path']);source_audit=read(path/'sensor_teacher_takeover_audit.json')
  assert source_audit['passed'] and source_audit['accepted_for_training'] and sha256(entry['path'])==entry['source_sha256']==row['source_sha256']
  receipts.append(dict(identity=row['identity'],role=row['role'],source_sha256=entry['source_sha256'],actual_valid_ticks=row['valid_expert_ticks'],audit_sha256=sha256(path/'sensor_teacher_takeover_audit.json')))
 assert sum(r['actual_valid_ticks'] for r in receipts)==audit['admitted_ticks'] and len(receipts)==len(entries)
 return dict(sorted(entries.items())),receipts

def aggregate():
 entries,receipts=closed_entries();registration=read(DATA/'registration.json');assert registration['admission_receipts']==receipts
 assert sha256(BUILDER)==registration['builder_sha256']
 spec=importlib.util.spec_from_file_location('sensor_teacher_pool',BUILDER);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 binding=registry_binding(COLLECTION/'training_expansion_registry.json');shutil.copyfile(PREVIOUS/'metadata.json',DATA/'metadata.json');counts={}
 chosen=read(ROOT/'correction_selection.json')
 for role in 'AB':
  dest=DATA/role;dest.mkdir(exist_ok=False)
  data=module.build(PREVIOUS/role/'state_data',dest/'state_data',role,entries,binding)
  assert len(data['splits']['train'])==118+len(entries) and len(data['splits']['validation'])==6 and not data['splits']['test']
  pair=chosen[role];saved=torch.load(pair['backend'],map_location='cpu',weights_only=False)
  front=saved['configuration']['base_checkpoint'];front_sha=saved['configuration']['base_sha256'];assert sha256(front)==front_sha
  atomic_json(dest/'continuation.json',dict(path=front,sha256=front_sha,statistics_sha256=sha256(dest/'state_data/statistics.pt'),source_root=str(PREVIOUS/role),reuse_index=str(PREVIOUS/role/'cache_index.json'),target_window_contract='recovery_onset_commit12_v1',learning_rate=3e-5,initialization='Data binding; frozen original complete parent, not a new frontend training',previous_backend=pair['backend'],previous_backend_sha256=pair['backend_sha256']))
  atomic_json(dest/'session.json',read(DATA/'session.json'));(dest/'shared_resources.json').symlink_to(DATA/'shared_resources.json')
  counts[role]=read(dest/'state_data/aggregation_complete.json')
 atomic_json(DATA/'gate.json',dict(passed=True,inherited_input_gate=str(PREVIOUS/'gate.json'),inherited_input_gate_sha256=sha256(PREVIOUS/'gate.json'),new_capture_sources=[str(Path(e['path']).parent.parent) for e in entries.values()],scope='Actual executed sensor-conditioned teacher suffixes, per-source camera/actor/action/reached-label audit passed'))
 atomic_json(DATA/'aggregate_complete.json',dict(complete=True,utc=time.time(),new_corrections=len(entries),new_actual_executed_ticks=sum(r['actual_valid_ticks'] for r in receipts),roles=counts,original118_retained=True,original6_validation_retained=True,final_test_opened=False))
 print(json.dumps(read(DATA/'aggregate_complete.json')))

def replay(task):
 identity,entry=task;torch.set_num_threads(1);began=time.time();conditions=[];poses=[];seconds=[];qualities=[]
 source=Path(entry['path']);assert sha256(source)==entry['source_sha256']
 actor_records=read(source.parent.parent/'sensor_actor_records.json')
 with h5py.File(source) as f:
  metadata=json.loads(f.attrs['metadata_json']);g=f['episodes'][entry['episode']];online=OnlineGeometry(profile(OLD_GEOMETRY),metadata)
  for tick in range(entry['length']):
   started=time.perf_counter();image=np.concatenate([g['frames/rgb_u8'][tick].astype(np.float32)/255.,g['frames/depth_m'][tick]],axis=1)
   condition=online.observe(image=image,depth_valid=g['frames/depth_valid'][tick].astype(bool),proprio=g['obs/proprio'][tick],actuator_target_rad=g['obs/actuator_target_rad'][tick],episode_id=0,step_id=tick)
   row=online.records[-1];recorded=actor_records[tick]
   expected=np.r_[np.asarray(recorded['actor'],dtype=np.float32)[87:137],float(recorded['quality']['lost']),min(recorded['quality']['stale_ticks'],60)/60.].astype(np.float32)
   assert np.array_equal(condition,expected),(identity,tick,float(np.max(np.abs(condition-expected))))
   conditions.append(condition);poses.append([row['object_est'],row['hole_est'],row['goal_est']]);qualities.append(row['quality']);seconds.append(time.perf_counter()-started)
 path=GEOMETRY/(identity+'.npz');np.savez_compressed(path,condition=np.asarray(conditions),poses=np.asarray(poses),seconds=seconds,lost=[q['lost'] for q in qualities],stale=[q['stale_ticks'] for q in qualities])
 assert not torch.cuda.is_initialized()
 row=dict(identity=identity,split='train',source_sha256=entry['source_sha256'],cache=str(path),cache_sha256=sha256(path),frames=len(conditions),lost=sum(q['lost'] for q in qualities),maximum_stale_ticks=max(q['stale_ticks'] for q in qualities),reinitializations=getattr(online.tracker,'reinitializations',[]),wall_s=time.time()-began,estimator_p50_s=float(np.quantile(seconds[12:],.5)),estimator_p95_s=float(np.quantile(seconds[12:],.95)),calibration=online.calibration,actual_teacher_geometry_exact=True,reused_exact=False)
 atomic_json(GEOMETRY/(identity+'.json'),row);return row

def geometry():
 assert read(DATA/'aggregate_complete.json')['complete'];assert not torch.cuda.is_initialized();began=time.time();GEOMETRY.mkdir(exist_ok=False)
 data=read(DATA/'A/state_data/data.json');old=read(OLD_GEOMETRY/'registration.json');registration=dict(old,utc=began,source=str(DATA),train=data['splits']['train'],validation=data['splits']['validation'],reuse_source=str(OLD_GEOMETRY),reuse_completion_sha256=sha256(OLD_GEOMETRY/'complete.json'),scope='Retain124 exact caches; independently replay all new actual student-prefix and sensor-teacher suffix histories; original geometry affine unchanged')
 atomic_json(GEOMETRY/'registration.json',registration);shutil.copyfile(OLD_GEOMETRY/'normalization.npz',GEOMETRY/'normalization.npz');rows=[]
 for original in read(OLD_GEOMETRY/'complete.json')['episodes']:
  identity=original['identity'];assert data['entries'][identity]['source_sha256']==original['source_sha256'];assert sha256(original['cache'])==original['cache_sha256']
  path=GEOMETRY/(identity+'.npz');path.symlink_to(Path(original['cache']).resolve());row=dict(original,cache=str(path),reused_exact=True,reused_from=original['cache']);atomic_json(GEOMETRY/(identity+'.json'),row);rows.append(row)
 assert len(rows)==124;entries,_=closed_entries();errors=[];tasks=dict(entries);precomputed=0
 staged=ROOT/'sensor_takeover01_geometry_staged_v1'
 if (staged/'complete.json').exists():
  prereg=read(staged/'registration.json');complete=read(staged/'complete.json')
  assert complete['source_registration_sha256']==sha256(staged/'registration.json')
  assert prereg['pipeline_script_sha256']==sha256(ROOT/'staging/sensor_takeover01/data_pipeline.py')
  assert prereg['prior_cache_completion_sha256']==sha256(OLD_GEOMETRY/'complete.json')
  for name,digest in prereg['source_sha256'].items():assert sha256(name)==digest
  cached={r['identity']:r for r in complete['episodes']}
  for identity,entry in entries.items():
   if identity not in cached:continue
   original=cached[identity];assert original['source_sha256']==entry['source_sha256'] and original['frames']==entry['length'] and original['actual_teacher_geometry_exact']
   assert sha256(original['cache'])==original['cache_sha256']
   path=GEOMETRY/(identity+'.npz');path.symlink_to(Path(original['cache']).resolve())
   row=dict(original,cache=str(path),precomputed_reuse=True,reused_from=original['cache']);atomic_json(GEOMETRY/(identity+'.json'),row);rows.append(row);del tasks[identity];precomputed+=1
 with ProcessPoolExecutor(max_workers=2) as pool:
  futures={pool.submit(replay,t):t[0] for t in tasks.items()}
  for future in as_completed(futures):
   try:rows.append(future.result())
   except Exception as exc:errors.append(dict(identity=futures[future],error=repr(exc)))
   atomic_json(GEOMETRY/'progress.json',dict(utc=time.time(),completed=len(rows),total=124+len(entries),errors=errors))
 if errors:
  atomic_json(GEOMETRY/'failed.json',dict(errors=errors));raise RuntimeError('Sensor replay failed; preserve evidence')
 assert set(r['identity'] for r in rows)==set(data['splits']['train']+data['splits']['validation'])
 assert sha256(GEOMETRY/'normalization.npz')==sha256(OLD_GEOMETRY/'normalization.npz')
 atomic_json(GEOMETRY/'complete.json',dict(complete=True,utc=time.time(),episodes=rows,train=118+len(entries),validation=6,frames=sum(r['frames'] for r in rows),reused=124,reconstructed=len(tasks),new_precomputed_reused=precomputed,all_new_conditions_exact_to_actual_teacher_actor=True,normalization_sha256=sha256(GEOMETRY/'normalization.npz'),wall_s=time.time()-began,test_opened=False))
 print(json.dumps(dict(geometry=True,reused=124,reconstructed=len(tasks),new_precomputed_reused=precomputed,wall_s=time.time()-began)))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['aggregate','geometry']);a=p.parse_args();(aggregate if a.mode=='aggregate' else geometry)()
