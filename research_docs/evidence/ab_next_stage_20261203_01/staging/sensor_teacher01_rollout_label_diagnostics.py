"""CPU source-derived scale, history and coverage audit of actual new demonstrations."""
import json,time
from pathlib import Path
import h5py,numpy as np,torch
from tools.ab_next_stage import ROOT,read
from visuotactile.compact import sha256
from visuotactile.local_feedback_adapter import measured_gate,CENTER_PROFILE
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import episode_metrics

def stats(values):
 v=np.asarray(values)
 return dict(n=int(v.size),p50=float(np.quantile(v,.5)),p95=float(np.quantile(v,.95)),maximum=float(v.max())) if v.size else dict(n=0)
source=ROOT/'sensor_teacher_round01_attempt01/learning_data_attempt01';data=read(source/'A/state_data/data.json');geometry={r['identity']:r for r in read(ROOT/'sensor_geometry_sensor_teacher01_v1/complete.json')['episodes']};rows=[]
for identity in data['aggregation']['new_training_ids']:
 entry=data['entries'][identity];path=Path(entry['path']).parent.parent
 with np.load(geometry[identity]['cache']) as z:condition=z['condition'];lost=z['lost'];stale=z['stale'];poses=z['poses']
 gate=measured_gate(torch.from_numpy(condition),CENTER_PROFILE).numpy();actors=np.asarray([x['actor'] for x in read(path/'sensor_actor_records.json')],np.float32)
 assert np.array_equal(actors[:,87:137],condition[:,:50])
 with h5py.File(path/'numeric.h5') as f:
  obs=f['episode/obs'];tr=f['episode/transition'];prop=obs['proprio'][:];before=tr['target_before_rad'][:];after=tr['target_after_rad'][:];command=tr['submitted_action'][:]
  assert np.array_equal(command,tr['expert_shadow_command'][:]);assert np.array_equal(before,obs['actuator_target_rad'][:])
  assert np.array_equal(before[1:],after[:-1]);executed=after-before
  complete=tr['native_success_diagnostic/complete'][:];assert complete.any()
  actual_q=tr['diagnostics_after/joint_position_rad'][:]
 row=dict(identity=identity,seed=entry['seed'],frames=len(gate),gate_positive=int((gate>0).sum()),gate_zero=int((gate==0).sum()),first_gate=int(np.flatnonzero(gate>0)[0]),source_sha256=entry['source_sha256'],original_execution_target_chain_exact=True,
  native_success=True,lost_ticks=int(lost.sum()),maximum_stale=int(stale.max()),
  native_normalized_action_abs=stats(np.abs(command)),issued_hand_delta_rad=stats(np.abs(executed[:,7:])),issued_arm_delta_rad=stats(np.abs(executed[:,:7])),
  target_to_reached_hand_rad=stats(np.abs(after[:,7:]-actual_q[:,7:])),
  scope='Submitted_action and expert_shadow_command are native normalized action, not joint radians. All learned u_expert targets are target_after_rad; issued/reached states distinguished; not a student result')
 rows.append(row)
assert not torch.cuda.is_initialized()
atomic_json(ROOT/'sensor_teacher01_source_diagnostics.json',dict(complete=True,utc=time.time(),rows=rows,new_actual_ticks=sum(x['frames'] for x in rows),center_eligible=sum(x['gate_positive'] for x in rows),center_zero=sum(x['gate_zero'] for x in rows),learning_change_selected=False,supersedes='sensor_teacher01_source_diagnostics_retired_v1.json',correction='Retired v1 posthoc diagnostic wrongly subtracted joint target from normalized native submitted_action. Actual aggregate record.command and all backend targets use target_after_rad and are unaffected. No learning decision used v1.'))
print(json.dumps(rows))
