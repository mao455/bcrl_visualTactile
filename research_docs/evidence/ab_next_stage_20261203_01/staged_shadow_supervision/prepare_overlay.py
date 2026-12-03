"""Stage separate unexecuted-teacher labels; no original source/cache writes or training."""
import json,time
from pathlib import Path
import h5py,numpy as np,torch
from tools.ab_next_stage import ROOT,read
from visuotactile.compact import sha256
from visuotactile.local_feedback_adapter import measured_gate,CENTER_PROFILE
from visuotactile.training_resources import atomic_json
VERSION='recorded_training_prefix_teacher_suggestions_v1';out=ROOT/'shadow_prefix_overlay_staged_v1';out.mkdir(exist_ok=False)
audit=read(ROOT/'shadow_prefix_support_v1.json');assert audit['complete'];data=read(ROOT/'correction_round04_attempt01/learning_data_attempt02/A/state_data/data.json')
geometry={x['identity']:x for x in read(ROOT/'sensor_geometry_reinitialize_r04_v1/complete.json')['episodes']};rows={}
for validation in audit['validation']:
 identity=validation['identity'];entry=data['entries'][identity];assert entry['split']=='train';numeric=Path(entry['path']).parent.parent/'numeric.h5';assert sha256(numeric)==validation['numeric_sha256']
 g=geometry[identity];assert sha256(g['cache'])==g['cache_sha256']
 with np.load(g['cache']) as f:condition=torch.from_numpy(f['condition'].copy())
 with h5py.File(numeric) as f:
  tr=f['episode/transition'];target=tr['dagger/expert_mapped_target_rad'][:];mask=tr['dagger/expert_label_valid'][:].astype(bool);source=tr['dagger/control_source'][:];previous=f['episode/obs/actuator_target_rad'][:]
 additional=(source==0)&(measured_gate(condition,CENTER_PROFILE)>0).numpy();assert not (additional&mask).any()
 p=out/(identity+'.npz');np.savez_compressed(p,suggestion_target=target,additional_mask=additional,executed_mask=mask,previous_target=previous,control_source=source)
 rows[identity]=dict(payload=str(p),payload_sha256=sha256(p),numeric=str(numeric),numeric_sha256=sha256(numeric),demonstration_sha256=entry['source_sha256'],additional_ticks=int(additional.sum()),executed_ticks=int(mask.sum()))
assert sum(x['additional_ticks'] for x in rows.values())==1360
manifest=dict(version=VERSION,utc=time.time(),scope='rear_training_only',executed=False,episodes=rows,expert_sha256=read(ROOT/'session.json')['expert_sha256'],geometry_complete_sha256=sha256(ROOT/'sensor_geometry_reinitialize_r04_v1/complete.json'),selection='All18 R04 admitted training sources; source0 and reliable center gate positive only, no transition masked ticks',status='staged only; not admitted or trained; complete history candidate autonomy required before decision')
atomic_json(out/'manifest.json',manifest);atomic_json(out/'profile.json',dict(version=VERSION,manifest=str(out/'manifest.json'),manifest_sha256=sha256(out/'manifest.json')));print(json.dumps(dict(staged=True,additional_suggestions=1360,executed=False,formal_updates=0)))
