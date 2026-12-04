"""Check staged actor stream on one complete real train history, against the deployed52 cache."""
import importlib.util,json,time
from pathlib import Path
import h5py,numpy as np,torch
from tools.ab_next_stage import ROOT,read
from visuotactile.sensor_feedback import profile,calibrated_metadata
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
torch.set_num_threads(2);started=time.time();path=ROOT/'staging/sensor_teacher_collection_candidate_v3.py'
s=importlib.util.spec_from_file_location('candidate_stream',path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
cache=ROOT/'sensor_geometry_reinitialize_r04_v1';cfg=profile(cache);data=read(ROOT/'correction_round04_attempt01/learning_data_attempt02/A/state_data/data.json');identity='r04_A_291204100';entry=data['entries'][identity]
index={x['identity']:x for x in read(cache/'complete.json')['episodes']};assert sha256(index[identity]['cache'])==index[identity]['cache_sha256']
expected=np.load(index[identity]['cache'])['condition'];assert sha256(entry['path'])==entry['source_sha256']
rows=[]
with h5py.File(entry['path']) as f:
 metadata=json.loads(f.attrs['metadata_json']);g=f['episodes'][entry['episode']];calibration=calibrated_metadata(read(cfg['calibration']),metadata);stream=m.SensorActorStream(calibration)
 assert len(expected)==595
 for tick in range(len(expected)):
  rgb=g['frames/rgb_u8'][tick].astype(np.float32)/255.;depth=g['frames/depth_m'][tick]
  packet=dict(image=torch.from_numpy(np.concatenate([rgb,depth],axis=1)[None]),depth_valid=torch.from_numpy(g['frames/depth_valid'][tick][None]),proprio=torch.from_numpy(g['obs/proprio'][tick][None]),actuator_target_rad=torch.from_numpy(g['obs/actuator_target_rad'][tick][None]),camera_time_s=torch.from_numpy(g['obs/camera_time_s'][tick][None]),time_s=torch.from_numpy(g['obs/time_s'][tick:tick+1]))
  actor=stream.observe(packet);rec=stream.records[-1];condition=np.r_[actor[0,87:137].numpy(),float(rec['quality']['lost']),min(rec['quality']['stale_ticks'],60)/60.].astype(np.float32)
  assert np.array_equal(condition,expected[tick]),(tick,float(np.max(np.abs(condition-expected[tick]))))
  assert actor.shape==(1,140) and np.isfinite(actor.numpy()).all()
  rows.append(dict(tick=tick,condition_exact=True,stage=rec['stage'],near_count=rec['near_count']))
assert not torch.cuda.is_initialized()
result=dict(passed=True,utc=time.time(),wall_s=time.time()-started,script_sha256=sha256(path),identity=identity,source_sha256=entry['source_sha256'],frames=len(rows),condition_exact_all_ticks=True,actor_finite_shape140=True,rows=rows,physics=0,formal_updates=0,scope='CPU recorded sensor history only; validates staged actor geometry and causal stage parity with existing deployed cache, not new expert execution or autonomous result')
atomic_json(ROOT/'sensor_teacher_stream_cpu_gate.json',result);print(json.dumps({k:v for k,v in result.items() if k!='rows'}))
