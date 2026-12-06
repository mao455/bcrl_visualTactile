"""Real trained B H12/actual-history CPU parity; no throughput promotion."""
import sys,importlib.util,json,time
from pathlib import Path
import torch,numpy as np
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
R=Path('outputs/visuotactile/run/ab_next_stage_20261203_01').resolve();O=R/'staging/matched_offline';start=time.time()
spec=importlib.util.spec_from_file_location('visuotactile.offline_planning',O/'visuotactile/offline_planning.py')
mod=importlib.util.module_from_spec(spec);sys.modules['visuotactile.offline_planning']=mod;spec.loader.exec_module(mod)
from visuotactile.offline_planning import predict_contiguous,matched_profile
from visuotactile.models.native_dp import load_policy
from visuotactile.native_data import visual_records,Episode
from visuotactile.frontend_sensor import attach
from visuotactile.continuous_vision import encode_dense
learning=R/'front_geometry_B_e60_attempt01';front=learning/'B/training/milestone_epoch_60.pt';dr=learning/'B/state_data'
data=json.loads((dr/'data.json').read_text());identity=data['splits']['train'][0];torch.set_num_threads(2)
saved=torch.load(front,map_location='cpu',weights_only=False);model=load_policy(saved,'cpu').requires_grad_(False).eval()
records=visual_records(dr,[identity],'G00',device='cpu');attach(records,data,model.frontend_geometry_profile)
record=records[identity];episode=Episode(dr,identity,'I-HistoryDP')
with torch.no_grad():conditions,anchors=encode_dense(model,record,episode=episode,stop=13,selected_anchors=torch.tensor([0,3,6,9,12]))
assert anchors.tolist()==[0,3,6,9,12] and model.horizon==12
rng=torch.Generator().manual_seed(7091)
with torch.no_grad():reference=torch.cat([model.predict(c[None],rng,scheduler_index_mode='host') for c in conditions])
rows=[]
for batch in [1,2,8]:
 for subset in [[0,1,2,3,4],[1,2,4]]:
  expected=reference[subset];receipt={}
  actual=predict_contiguous(model,conditions[subset],anchors[subset],configuration=matched_profile(batch,12,3),receipt=receipt)
  error=float((actual-expected).abs().max());rows.append(dict(batch=batch,anchors=anchors[subset].tolist(),maximum_error_rad=error,exact=torch.equal(actual,expected),receipt=receipt))
  assert error<=1e-5 and torch.isfinite(actual).all()
assert not torch.cuda.is_initialized()
np.savez(O/'actual_B_conditions.npz',conditions=conditions.numpy(),anchors=anchors.numpy(),reference=reference.numpy())
atomic_json(O/'actual_cpu_gate.json',dict(passed=True,utc=time.time(),role='B',H=12,K=3,ddim=16,training_history=identity,
 frontend=str(front),frontend_sha256=sha256(front),source_sha256=data['entries'][identity]['source_sha256'],rows=rows,
 condition_source='13 actual training history frames, current learned geometry, causal dense encoder',
 condition_artifact_sha256=sha256(O/'actual_B_conditions.npz'),physics_episodes=0,updates=0,
 production_changed=False,wall_s=time.time()-start,scope='CPU actual trained model parity, no GPU or complete cache speed claim'))
print(json.dumps(dict(passed=True,max_error_rad=max(r['maximum_error_rad'] for r in rows),wall_s=time.time()-start)))
