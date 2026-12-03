"""Read-only limits of same-weight paired development reproducibility."""
import json,time
import h5py,numpy as np,torch
from tools.ab_next_stage import ROOT,read
from visuotactile.training_resources import atomic_json

torch.set_num_threads(2);rows=[]
for role in 'AB':
 aroot=ROOT/f'local_feedback_r04_eval_{role}_e60_attempt01';broot=ROOT/f'rear_reinitialize_r04_eval_{role}_attempt01'
 assignments=[{x['case']:x for x in read(p/'paired_queue_assignments.json')} for p in [aroot,broot]]
 plans=[read(p/'plan.json') for p in [aroot,broot]];assert plans[0]['pairs']==plans[1]['pairs']
 for case in plans[0]['cases']:
  paths=[p/case['name'] for p in [aroot,broot]]
  if not all(read(p/'result.json')['software_complete'] and read(p/'result.json')['legal'] for p in paths):continue
  rng=[torch.load(p/'sampler_rng_start.pt',map_location='cpu',weights_only=False) for p in paths]
  obs=[];p0=[]
  for p in paths:
   with h5py.File(p/'numeric.h5') as f:
    obs.append({k:v[0] for k,v in f['episode/obs'].items()})
   with np.load(p/'plans.npz') as z:p0.append(z['plans'][0].copy())
  differences={k:float(np.max(np.abs(obs[0][k].astype(float)-obs[1][k].astype(float)))) for k in obs[0] if not np.array_equal(obs[0][k],obs[1][k])}
  rows.append(dict(role=role,seed=case['spec']['seed'],rng_state_equal=torch.equal(rng[0]['generator_state'],rng[1]['generator_state']),actual_paired_queue_assignments=[v[case['name']] for v in assignments],numeric_first_observation_exact=not differences,numeric_first_observation_differences=differences,first_plan_max_abs_difference_rad=float(np.max(np.abs(p0[0]-p0[1]))),raw_rgb_depth_or_encoded_features_saved=False))
summary=dict(pairs=len(rows),same_rng_start=sum(r['rng_state_equal'] for r in rows),same_all_recorded_numeric_first_obs=sum(r['numeric_first_observation_exact'] for r in rows),first_plans_different=sum(r['first_plan_max_abs_difference_rad']>0 for r in rows))
assert not torch.cuda.is_initialized()
atomic_json(ROOT/'initial_input_drift_v2.json',dict(utc=time.time(),summary=summary,rows=rows,physics_episodes=0,optimizer_updates=0,final_test_opened=False,conclusion='Same full weights and diffusion RNG state do not establish identical full input or arithmetic. Some first numeric observations match exactly but first plans differ. RGB/depth images and encoded features were not retained in these evaluation records, so the earliest observed difference is the plan and its cause remains unresolved. The paired-queue assignment wrapper resets each lane generator once at episode admission, as recorded in paired_queue_assignments.json; it never reseeds at replanning. The generic sampler audit lifetime string is not sufficient to infer active reset behavior. Version1 incorrectly inferred no per-case reset by inspecting only the alternate helper and is retired; numeric comparison results are unchanged. Do not call the trajectories exact counterfactual replays or attribute individual retained/lost successes causally to reacquisition.'))
print(json.dumps(summary))
