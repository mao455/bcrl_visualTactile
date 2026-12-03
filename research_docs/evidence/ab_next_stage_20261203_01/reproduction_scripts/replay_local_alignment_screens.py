"""Compare existing causal screens on closed old/fresh development; add no labels."""
import json,time
import h5py,numpy as np
from tools.ab_next_stage import ROOT,read
from visuotactile.adaptive_takeover import profile as adaptive
from visuotactile.phase_takeover import profile as phase
from visuotactile.deviation_takeover import profile as regression
from visuotactile.takeover_trigger import make_trigger,observe_transition
from visuotactile.training_resources import atomic_json
profiles=dict(adaptive_never_alignment=adaptive('alignment',never_entered_only=True),phase_alignment35=phase('alignment'),regression_near=regression('near'))
rows=[]
for cohort in ['old8','fresh8']:
 for role in 'AB':
  roots=(ROOT.glob(f'local_feedback_eval_{role}_e60_attempt*') if cohort=='old8' else (ROOT/'fresh_local_development_20261204_01').glob(f'{role}_local_attempt*'))
  completed=[p for p in roots if p.is_dir() and (p/'project_complete.json').exists()]
  assert len(completed)==1,(cohort,role,completed)
  root=completed[0];assert read(root/'project_exit.json')['children_reaped']
  for case in read(root/'plan.json')['cases']:
   path=root/case['name'];result=read(path/'result.json');assert result['software_complete']
   row=dict(cohort=cohort,role=role,seed=case['spec']['seed'],path=str(path),legal=result['legal'],success=result['success'],first_triggers={})
   if result['legal']:
    triggers={k:make_trigger(v,10**9) for k,v in profiles.items()}
    with h5py.File(path/'numeric.h5') as f:
     tr=f['episode/transition'];n=len(tr['step_id']);assert not np.any(tr['expert_shadow_command'][:])
     keys=['diagnostics_after/object_pose_w','diagnostics_after/palm_body_pose_w','object_contact_force_w','native_keypoints_max_dist','diagnostics_before/successes','diagnostics_after/successes','diagnostics_before/goal_pose_w','diagnostics_after/goal_pose_w']
     arrays={k:tr[k][:] for k in keys}
     for tick in range(n):
      transition={}
      for key,value in arrays.items():
       levels=key.split('/');d=transition
       for level in levels[:-1]:d=d.setdefault(level,{})
       d[levels[-1]]=np.asarray(value[tick])[None]
      for name,trigger in triggers.items():
       if name not in row['first_triggers'] and observe_transition(trigger,tick,transition) is not None:row['first_triggers'][name]=trigger.receipt()
    row['ticks']=n
   rows.append(row)
summary=[]
for cohort in ['old8','fresh8']:
 for role in 'AB':
  chosen=[r for r in rows if r['cohort']==cohort and r['role']==role]
  for name in profiles:
   summary.append(dict(cohort=cohort,role=role,screen=name,opportunities=len(chosen),legal=sum(r['legal'] for r in chosen),
    covered_failed=sum(r['legal'] and not r['success'] and name in r['first_triggers'] for r in chosen),
    covered_success=sum(r['legal'] and r['success'] and name in r['first_triggers'] for r in chosen)))
atomic_json(ROOT/'local_alignment_screen_replay.json',dict(utc=time.time(),profiles=profiles,rows=rows,summary=summary,physics_episodes=0,labels_added=0,
 final_test_opened=False,scope='Existing complete development only; actual causal screens, not expert recoverability or physical counterfactual; development labels never enter training'))
print(json.dumps(summary))
