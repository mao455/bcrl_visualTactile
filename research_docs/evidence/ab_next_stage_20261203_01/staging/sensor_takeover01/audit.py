"""Actual executed suffix/actor/queue audit; keep every registered opportunity."""
import json,time
from pathlib import Path
import h5py,numpy as np,torch
from tools.ab_next_stage import ROOT,PROJECT,read
from tools.tight_fresh_expert_counterfactual import load_model
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.state_benchmark import audit_dagger_capture
from visuotactile.narrow_data import dagger_record,record
from visuotactile.sensor_expert_bridge import ActorBridge
from visuotactile.training_expansion import validate_capture_binding,read_registry
from visuotactile.camera_validity import inspect_capture
from visuotactile.precision import state_fp32

@torch.no_grad()
def main():
 torch.set_num_threads(2);state_fp32();parent=ROOT/'sensor_takeover01_attempt01';tracking=read(parent/'transition.json');assert tracking['finished_utc']
 registration=read(parent/'registration.json');session=read(ROOT/'session.json');assert sha256(session['expert_checkpoint'])==session['expert_sha256']
 model=load_model(Path(session['expert_checkpoint']),141,PROJECT);rows=[];entries={};intervals=[]
 for attempt in tracking['attempts']:
  root=Path(attempt['root']);end=read(root/'project_exit.json');assert end['children_reaped'];intervals.append((read(root/'project_job_started.json')['utc'],end['utc']))
 for role in 'AB':
  attempt=[x for x in tracking['attempts'] if x['role']==role][-1];root=Path(attempt['root']);plan=read(root/'plan.json');registry=read_registry(plan['training_expansion_registry'])
  for spec in plan['specs']:
   path=root/spec['identity'];result_path=path/'result.json';r=read(result_path) if result_path.exists() else {}
   row=dict(role=role,identity=spec['identity'],seed=spec['seed'],path=str(path),legal=bool(r.get('legal')),software_complete=bool(r.get('software_complete')),technical_unknown=not r.get('software_complete',False),illegal=bool(r.get('software_complete') and not r.get('legal')),switched=False,expert_rescue=False,unassisted_success=False,valid_expert_ticks=0,accepted_for_training=False)
   if not row['software_complete'] or not row['legal']:rows.append(row);continue
   capture=audit_dagger_capture(path,plan['pair']);assert capture['passed'];atomic_json(path/'capture_audit.json',capture)
   with np.load(path/'plans.npz') as archive:
    assert list(archive['plans'].shape)==[(r['steps']+plan['K']-1)//plan['K'],24 if role=='A' else 12,29]
   assert r['plan_hz']==60/plan['K'] and r['residual_hz']==60 and r['physics_hz']==120
   records=read(path/'sensor_actor_records.json');bridge=ActorBridge(read(path/'sensor_calibration.json'));errors=[]
   source=Path(r['dataset_capture']['path']);assert source==path/'demonstration/data.h5' and sha256(source)==r['dataset_capture']['sha256']
   registered=registry['families'][spec['family']]
   entry=dict(path=str(source),episode=spec['identity'],length=r['steps'],family=spec['family'],split='train',source_sha256=sha256(source),seed=spec['seed'],trajectory_kind='expert_takeover_v1',source_identity=registered['source_identity'],initial_configuration_sha256=registered['configuration_sha256'],training_expansion=plan['training_expansion_registry'],teacher_observation_source='repaired_rgbd_fk_actor140_v1')
   _,metadata,_=record(source,episode=entry['episode'],privileged=False);validate_capture_binding(entry,metadata)
   assert metadata['actor_observation_source']=='explicit_sensor_provider' and metadata['expert_model_sha256']==plan['expert_sha256']
   with h5py.File(path/'numeric.h5') as f,h5py.File(source) as comp:
    obs=f['episode/obs'];tr=f['episode/transition'];dg=tr['dagger'];n=len(records);assert n==r['steps']
    actors=tr['expert_actor_input_diagnostic'][:];raw=tr['expert_raw_policy_mean_before_clip'][:];cg=comp['episodes'][entry['episode']]
    assert np.array_equal(actors[:,:140],np.array([x['actor'] for x in records],dtype=np.float32)) and np.all(actors[:,140]==50)
    assert np.array_equal(actors,cg['transition/expert_actor_input_diagnostic'][:]) and np.array_equal(raw,cg['transition/expert_raw_policy_mean_before_clip'][:])
    assert np.array_equal(np.clip(raw,-1,1),tr['expert_shadow_command'][:])
    state=model.get_default_rnn_state();pred=[]
    for tick,rec in enumerate(records):
     assert rec['tick']==tick
     bridge.advance(rec['object_est'],rec['hole_est'],tick);goal=bridge.goal(rec['hole_est']);assert bridge.stage==rec['stage'] and bridge.near_count==rec['near_count']
     rebuilt=bridge.build(obs['proprio'][tick],obs['actuator_target_rad'][tick],rec['object_est'],goal)
     errors.append(float(np.max(np.abs(rebuilt-rec['actor']))));assert np.allclose(rec['camera_time_s'],rec['control_time_s'],atol=1e-8,rtol=0)
     output=model(dict(is_train=False,prev_actions=None,obs=torch.from_numpy(actors[tick:tick+1]),rnn_states=state));state=output['rnn_states'];pred.append(output['mus'][0].numpy())
    replay_error=float(np.max(np.abs(np.stack(pred)-raw)));assert max(errors)<1e-6 and replay_error<1e-4
    valid=dg['expert_label_valid'][:].astype(bool);control=dg['control_source'][:];switches=np.flatnonzero(control==1)
    assert not valid[control==0].any() and np.all(np.diff(control.astype(int))>=0)
    assert np.array_equal(dg['u_expert'][:][valid],tr['target_after_rad'][:][valid])
    assert np.array_equal(dg['q_reached'][:],tr['diagnostics_after/joint_position_rad'][:])
    success=bool(tr['native_success_diagnostic/complete'][:].any());assert success==r['success']
    assert int(valid.sum())==capture['valid_expert_ticks']==r['dagger']['expert_valid_ticks']
    trigger=r['dagger']['trigger_receipt'];assert trigger['configuration']==plan['takeovers'][spec['identity']]['trigger'] and trigger['fallback_tick']==10**9
    if len(switches):
     switch=int(switches[0]);assert switch==trigger['actual_scheduled_takeover_tick'] and not valid[:switch+2].any()
     if valid.any():assert np.flatnonzero(valid)[0]==switch+2
     assert not trigger['ever_entered_15mm'] and trigger['at_trigger']['held12'] and trigger['at_trigger']['qualifies']
    else:assert not valid.any()
   visual=inspect_capture(source);assert visual['passed']
   accepted=bool(len(switches) and success and valid.any())
   if accepted:
    values,_,_=dagger_record(entry,include_geometry=False);assert np.array_equal(values['supervision_mask'].numpy(),valid);entries[entry['episode']]=entry
   atomic_json(path/'sensor_teacher_takeover_audit.json',dict(passed=True,full_actual_teacher_replay_max_abs=replay_error,actor_rebuild_max_abs=max(errors),continuous_teacher_from_tick0=True,actual_suffix_only=True,source_sha256=entry['source_sha256'],visual=visual,accepted_for_training=accepted))
   row.update(switched=bool(len(switches)),expert_rescue=bool(len(switches) and success),unassisted_success=bool(not len(switches) and success),valid_expert_ticks=int(valid.sum()),accepted_for_training=accepted,steps=n,full_actual_teacher_replay_max_abs=replay_error,source_sha256=entry['source_sha256']);rows.append(row)
 assert len(rows)==registration['opportunities']==16 and {x['identity'] for x in rows}=={x['name'] for x in registration['cases']}
 summaries=[]
 for role in 'AB':
  selected=[r for r in rows if r['role']==role];summaries.append(dict(role=role,opportunities=len(selected),legal_complete=sum(r['software_complete'] and r['legal'] for r in selected),**{k:sum(r[k] for r in selected) for k in ['technical_unknown','illegal','switched','expert_rescue','unassisted_success','valid_expert_ticks','accepted_for_training']}))
 merged=[]
 for start,end in sorted(intervals):
  if merged and start<=merged[-1][1]:merged[-1][1]=max(end,merged[-1][1])
  else:merged.append([start,end])
 atomic_json(parent/'correction_entries.json',entries)
 summary=dict(complete=True,utc=time.time(),rows=rows,summaries=summaries,all_attempts_reaped=True,owner_union_s=sum(b-a for a,b in merged),admitted_corrections=len(entries),admitted_ticks=sum(r['valid_expert_ticks'] for r in rows if r['accepted_for_training']),final_test_opened=False,scope='Actual sensor-conditioned teacher after complete student prefix; expert rescue is not autonomous success; eight train families explicitly revisited, no hidden-state counterfactual; every opportunity retained')
 atomic_json(parent/'summary.json',summary);print(json.dumps(summary))
 assert not torch.cuda.is_initialized()
if __name__=='__main__':main()
