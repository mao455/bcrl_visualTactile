"""Relate actual measured local-gate onset to retrospective failure-stage diagnostics."""
import json,time
import h5py,numpy as np,torch
from tools.ab_next_stage import ROOT,read
from visuotactile.local_feedback_adapter import measured_gate
from visuotactile.vitac_report import episode_metrics
from visuotactile.training_resources import atomic_json
rows=[]
for role in 'AB':
 root=ROOT/f'local_feedback_r04_eval_{role}_e60_attempt01';assert read(root/'project_exit.json')['children_reaped']
 for c in read(root/'plan.json')['cases']:
  p=root/c['name'];r=read(p/'result.json')
  if not r['legal']:continue
  logged=read(p/'native_inference_timing.json')['sensor_geometry']['rows'];condition=torch.tensor([x['condition'] for x in logged]);gate=measured_gate(condition).numpy();metrics=episode_metrics(p);first=int(np.flatnonzero(gate>0)[0]) if (gate>0).any() else None
  with h5py.File(p/'numeric.h5') as f:
   tr=f['episode/transition'];key=tr['native_keypoints_max_dist'][:];stage=tr['diagnostics_before/successes'][:];forces=tr['object_contact_force_w'][:]
  near=(stage==0)&(key<=.06);gate_start_truth_distance=float(key[first]) if first is not None else None
  quality=np.asarray([x['quality']['lost'] or x['quality']['stale_ticks']>4 for x in logged]);truth_near_reliable=near&~quality
  rows.append(dict(role=role,seed=c['spec']['seed'],success=r['success'],ticks=r['steps'],**metrics,first_positive_gate=first,gate_positive_ticks=int((gate>0).sum()),native_distance_at_first_gate_m=gate_start_truth_distance,first_gate_before_retrospective_held=bool(first is not None and (metrics['first_held_tick'] is None or first<metrics['first_held_tick'])),stage0_near60_ticks=int(near.sum()),stage0_near60_gate_zero_ticks=int((near&(gate==0)).sum()),stage0_near60_unreliable_ticks=int((near&quality).sum()),stage0_near60_reliable_gatezero_ticks=int((truth_near_reliable&(gate==0)).sum()),maximum_stale=max(x['quality']['stale_ticks'] for x in logged)))
atomic_json(ROOT/'local_feedback_r04_gate_stage.json',dict(utc=time.time(),rows=rows,formal_updates=0,new_physics=0,truth_only_diagnostic=True,scope='Stage metrics are retrospective, not intervention triggers; gate from actual online estimated condition only; cannot infer causality or precise counterfactual from stage order',final_test_opened=False))
print(json.dumps(rows))
