"""Read-only takeover verification over already completed train captures."""
import json,pathlib,collections,h5py,numpy as np
base=pathlib.Path('/home/CNS2025331827/docs/bc+rl_RSS/outputs/visuotactile/run/tight_dagger_matched_20261112_01/round_01')
out=pathlib.Path(__file__).parent
result={'new_simulations':0,'optimizer_updates':0,'source_tree':'/home/CNS2025331827/docs/bc+rl_RSS_takeover_phase_01','groups':{},'samples':[],'interpretation':'Actual student-state takeover with existing native observation/action delays. Contact loss is observable deviation, not a proven trajectory-relative failure cause. Recovery successes are expert outcomes, not student autonomous performance.'}
for name,indices in [('QG01',[0,2,4]),('G01',[0,2,6])]:
 rows=json.load(open(base/name/'collection_results.json'))
 taken=[r for r in rows if r.get('result',{}).get('dagger',{}).get('takeover_triggered')]
 lost=[r for r in taken if r['result']['dagger']['recovery_coverage']['deviation']['contact_loss_before_switch'] is True]
 result['groups'][name]=dict(attempts=len(rows),takeovers=len(taken),expert_successes=sum(r['result']['success'] for r in taken),expert_failures=sum(not r['result']['success'] for r in taken),accepted=sum(r.get('accepted',False) for r in rows),software_errors=sum(bool(r.get('error')) for r in rows),contact_loss_takeovers=len(lost),contact_loss_then_expert_success=sum(r['result']['success'] for r in lost),phases=dict(collections.Counter(r['result']['dagger']['recovery_coverage']['phase'] for r in taken)))
 for index in indices:
  row=rows[index];root=base/name/'episodes'/row['identity'];r=row['result'];s=row['takeover_tick']
  with h5py.File(root/'numeric.h5') as stream:
   g=stream['episode'];tr=g['transition'];d=tr['dagger'];meta=json.loads(stream.attrs['metadata_json'])
   q=tr['diagnostics_before/joint_position_rad'][:];limits=np.asarray(meta['joint_limits_rad'],dtype=np.float32)[0]
   qnorm=2*(q-limits[:,0])/(limits[:,1]-limits[:,0])-1;actor=tr['expert_actor_input_diagnostic'][:]
   # Native observation DR may choose any of the latest three actual observations.
   lag_errors=np.stack([np.max(np.abs(actor[:,:29]-qnorm[np.maximum(0,np.arange(len(q))-lag)]),axis=1) for lag in range(meta['config']['domain_randomization']['obs_delay_max'])],axis=1)
   matches=lag_errors.min(1); selected_lag=lag_errors.argmin(1)
   ticks=np.arange(len(q));source=d['expert_source_step'][:].astype(int);control=d['control_source'][:].astype(bool);valid=d['expert_label_valid'][:].astype(bool);queue=d['expert_queue_length'][:]
   expected_valid=control&(ticks>=s+queue-1)&(source>=s)
   errors={
    'expert_actor_joint_position_within_native_observation_delay':float(matches.max()),
    'expert_previous_target_is_actual_previous_target':float(abs(d['previous_issued'][:]-tr['target_before_rad'][:]).max()),
    'queue_selected_action_matches_recorded_source_tick':float(abs(d['expert_delayed_action'][:]-d['expert_clipped_action'][:][source]).max()),
    'expert_label_matches_actual_target':float(abs(d['u_expert'][:][valid]-tr['target_after_rad'][:][valid]).max()),
    'q_reached_matches_actual_after':float(abs(d['q_reached'][:]-tr['diagnostics_after/joint_position_rad'][:]).max()),
    'expert_conversion_matches_actual_target':float(abs(d['expert_mapped_target_rad'][:][control]-tr['target_after_rad'][:][control]).max())}
   for key,value in errors.items():assert value<=1e-6,(row['identity'],key,value)
   assert np.array_equal(valid,expected_valid)
   ep=g['obs/episode_id'][s-1:s+3];step=g['obs/step_id'][s-1:s+3];stage=tr['diagnostics_before/native_stage_step'][s-1:s+3]
   assert len(set(ep.tolist()))==1 and np.array_equal(step,np.arange(s-1,s+3))
   assert np.array_equal(stage,np.arange(s-1,s+3))
   sample=dict(group=name,identity=row['identity'],takeover_tick=s,first_legal_tick=int(np.flatnonzero(valid)[0]),steps=r['steps'],success=r['success'],reasons=r['reasons'],observed_contact_loss_before_switch=r['dagger']['recovery_coverage']['deviation']['contact_loss_before_switch'],native_stage_steps_around_switch=stage.tolist(),episode_ids_around_switch=ep.tolist(),observation_delay_lag_counts=dict(collections.Counter(str(x) for x in selected_lag)),checks=errors,mask_exact=True,source=str(root/'numeric.h5'))
   result['samples'].append(sample)
result['passed']=True
(out/'evidence.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
