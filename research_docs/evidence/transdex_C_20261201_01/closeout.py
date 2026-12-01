"""Read-only numeric and lifecycle audit after C's registered opportunities."""
import collections,json,time
from pathlib import Path
import h5py,numpy as np,psutil
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import write_csv,initial_pair_error
ROOT=Path('outputs/visuotactile/run/transdex_C_20261201_01').resolve()
def read(p):return json.loads(Path(p).read_text())
def main():
 assert (ROOT/'startup_recovery_complete.json').exists()
 freeze=read(ROOT/'final32/freeze.json');drift=[]
 for name,expected in freeze['source_sha256'].items():
  if sha256(name)!=expected:drift.append(name)
 assert not drift,drift
 rows=[];admissions=[];initial=[];attempts=[];physical=collections.Counter()
 for wave in sorted((ROOT/'final32').rglob('plan.json')):
  d=wave.parent;p=read(wave);exit=read(d/'worker_exit.json');owner=ROOT/'owners'/('recovery_'+d.name if d.parent.name=='startup_recovery01' else d.name)
  logs=(owner/'project_stage_00.log').read_text(errors='replace') if (owner/'project_stage_00.log').exists() else ''
  category=exit.get('reason') or ('RAM reserve' if 'RuntimeError: RAM reserve' in logs else 'software_complete' if exit['returncode']==0 else 'other')
  attempts.append(dict(wave=str(d),cases=len(p['cases']),returncode=exit['returncode'],reason=category,initialized=(d/'initialization.json').exists(),tree_supervision='observed_processes' in exit))
  for case in p['cases']:
   c=d/case['name'];path=c/'result.json'
   if (c/'actual_layout_admission.json').exists():
    v=read(c/'actual_layout_admission.json');assert v['passed'];admissions.append(dict(case=case['name'],wave=str(d),passed=True,rows=v['rows']))
   if (c/'paired_initial_values.json').exists():
    v=initial_pair_error(c,ROOT/'audit/historical_B'/str(case['spec']['seed']));initial.append(dict(case=case['name'],wave=str(d),**v))
   if not path.exists() or not read(path).get('legal'):continue
   v=read(path);physical[case['spec']['seed']]+=1
   with h5py.File(c/'numeric.h5') as f:
    t=f['episode/transition'];obs=f['episode/obs'];request=t['position_requested_rad'][:];applied=t['position_applied_rad'][:];target=t['actuator_substep_target_rad'][:];q=t['physics_samples/joint_position_rad'][:]
    ct=obs['contact_time_s'][:];cam=obs['camera_time_s'][:];now=obs['time_s'][:]
    row=dict(case=case['name'],steps=v['steps'],request_applied_max_abs_rad=float(np.abs(request-applied).max()),applied_two_substep_target_max_abs_rad=float(np.abs(applied[:,None]-target).max()),joint_target_tracking_rmse_rad=float(np.sqrt(np.mean((q-target)**2))),physics_samples=q.shape[1],tactile_samples=obs['contact_substeps_w_N'].shape[1],two_sample_stamp_gap_s=float(np.median(ct[:,1]-ct[:,0])),maximum_camera_age_s=float((now[:,None]-cam).max()),future_camera_frames=int((cam>now[:,None]+1e-6).sum()),duration_sim_s=v['duration_sim_s'],timeout=v['reasons']['timeout'],native_subgoals=v['native_subgoals'])
   timing=read(c/'native_inference_timing.json');row.update(timing['batch_observed_counts']);assert row['backend_updates']==v['steps'] and row['history_updates']==v['steps'];assert row['physics_samples']==row['tactile_samples']==2;assert row['future_camera_frames']==0
   row['sampler_start']=read(c/'sampler_episode_reset.json');assert row['sampler_start']['seed']==7091
   rows.append(row)
  for v in read(d/'wave_profiles.json') if (d/'wave_profiles.json').exists() else []:
   report=v['vision_execution'];assert report['calls']==0
   role=report['roles']['C'];assert role['dino_forward_calls']==0 and not role['force_used_in_point_selection'];assert role['real_lanes']==v['active_lane_steps']
 assert max(physical.values())==1,physical
 write_csv(ROOT/'audit/execution_chain.csv',rows);atomic_json(ROOT/'audit/all_attempts.json',attempts);atomic_json(ROOT/'audit/layout_and_initial_checks.json',dict(admissions=admissions,initial=initial))
 processes=[]
 for p in psutil.process_iter(['pid','cmdline','create_time']):
  args=p.info['cmdline'] or []
  if '-m' in args and any(x.startswith(str(ROOT)+'/') for x in args) and any(x in args for x in ['visuotactile.state_resources','tools.tight_evaluate','tools.tight_project']):processes.append(p.info)
 assert not processes,processes
 intervals=[];missing=[]
 for owner in [ROOT,*[p for p in (ROOT/'owners').iterdir() if p.is_dir()]]:
  start=owner/'project_job_started.json';end=owner/'project_exit.json'
  if start.exists():
   if end.exists():intervals.append((read(start)['utc'],read(end)['utc']))
   else:missing.append(str(owner))
 merged=[]
 for a,b in sorted(intervals):
  if merged and a<=merged[-1][1]:merged[-1][1]=max(merged[-1][1],b)
  else:merged.append([a,b])
 outcome=read(ROOT/'final32/complete.json');unknown=outcome['technical_incomplete'];k=outcome['strict_success']
 report=dict(utc=time.time(),runtime_source_hashes_verified=len(freeze['source_sha256']),runtime_source_drift=drift,complete_legal_episodes=len(rows),complete_control_ticks=sum(r['steps'] for r in rows),reset_layout_admissions=len(admissions),observable_initial_checks=len(initial),observable_initial_passed=sum(v['passed'] for v in initial),duplicate_complete_physical_families=[],worker_attempts=len(attempts),worker_reasons=dict(collections.Counter(a['reason'] for a in attempts)),max_request_applied_error_rad=max(x['request_applied_max_abs_rad'] for x in rows),max_substep_target_error_rad=max(x['applied_two_substep_target_max_abs_rad'] for x in rows),owner_interval_union_seconds=sum(b-a for a,b in merged),missing_owner_exit_receipts=missing,remaining_C_processes=processes,cleanup_scope='19 exact C orphan processes only; original outer children_reaped receipts were incomplete and are corrected by orphan_cleanup_registration/result',success_identification_interval_over32=[k/32,(k+unknown)/32],raw_difference_identification_pp=[100*(k-6)/32,100*(k+unknown-6)/32],resource_time_scope='CPU/GPU owner wall intervals include waits/failures; not GPU hours',original_data_or_model_paths_deleted=0)
 atomic_json(ROOT/'audit/final_closeout.json',report);print(json.dumps(report),flush=True)
if __name__=='__main__':main()
