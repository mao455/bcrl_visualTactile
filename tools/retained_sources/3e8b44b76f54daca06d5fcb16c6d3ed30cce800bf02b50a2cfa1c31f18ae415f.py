"""Replay alternative registered causal screens on unassisted training trajectories."""
import json,time
from pathlib import Path
import h5py,numpy as np
from visuotactile.phase_takeover import profile as phase
from visuotactile.deviation_takeover import profile as regression
from visuotactile.takeover_trigger import make_trigger,observe_transition
from visuotactile.training_resources import atomic_json
R=Path('outputs/visuotactile/run/ab_next_stage_20261203_01');C=R/'correction_round01_recovery01'
profiles=dict(regression_any=regression('any'),regression_near=regression('near'),
 phase_alignment=phase('alignment'),phase_near=phase('near'),phase_weakening=phase('weakening'),phase_post=phase('post_subgoal'))
rows=[]
for role in 'AB':
 root=C/f'collect_{role}_attempt01';plan=json.loads((root/'plan.json').read_text())
 for case in plan['cases']:
  p=root/case['name'];result=json.loads((p/'result.json').read_text())
  if result['dagger']['recovery_coverage'].get('switch_tick') is not None:continue
  triggers={k:make_trigger(v,10**9) for k,v in profiles.items()};first={}
  with h5py.File(p/'numeric.h5') as f:
   tr=f['episode/transition'];n=len(tr['step_id'])
   keys=['diagnostics_after/object_pose_w','diagnostics_after/palm_body_pose_w','object_contact_force_w',
    'native_keypoints_max_dist','diagnostics_before/successes','diagnostics_after/successes',
    'diagnostics_before/goal_pose_w','diagnostics_after/goal_pose_w']
   arrays={k:tr[k][:] for k in keys}
   for tick in range(n):
    transition={}
    for key,value in arrays.items():
     levels=key.split('/');d=transition
     for level in levels[:-1]:d=d.setdefault(level,{})
     d[levels[-1]]=np.asarray(value[tick])[None]
    for name,trigger in triggers.items():
     if name not in first and observe_transition(trigger,tick,transition) is not None:first[name]=trigger.receipt()
  rows.append(dict(role=role,seed=case['spec']['seed'],success=result['success'],ticks=n,actual_takeover=False,
    original_screen=case['dagger']['trigger'],alternative_first_triggers=first))
summary={name:dict(covered_failed=sum(not r['success'] and name in r['alternative_first_triggers'] for r in rows),
 covered_unassisted_success=sum(r['success'] and name in r['alternative_first_triggers'] for r in rows)) for name in profiles}
atomic_json(C/'alternative_screen_replay.json',dict(utc=time.time(),rows=rows,summary=summary,
 failed_opportunities=sum(not r['success'] for r in rows),scope='Completed old training student-only histories; alternative screens do not prove expert recoverability or physical counterfactual; no new labels/physics',
 final_test_opened=False))
print(json.dumps(summary))
