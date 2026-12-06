"""Causal post-subgoal screen replay; development diagnostics, never training labels."""
import json,time
import h5py,numpy as np
from tools.ab_next_stage import ROOT,read
from visuotactile.phase_takeover import profile
from visuotactile.takeover_trigger import make_trigger,observe_transition
from visuotactile.training_resources import atomic_json
rows=[]
for role in 'AB':
    root=ROOT/f'r02_eval_{role}_e60_attempt01';assert read(root/'project_exit.json')['children_reaped']
    for case in read(root/'plan.json')['cases']:
        path=root/case['name'];trigger=make_trigger(profile('post_subgoal'),10**9);receipt=None
        with h5py.File(path/'numeric.h5') as f:
            tr=f['episode/transition'];n=len(tr['step_id'])
            keys=['diagnostics_after/object_pose_w','diagnostics_after/palm_body_pose_w','object_contact_force_w','native_keypoints_max_dist','diagnostics_before/successes','diagnostics_after/successes','diagnostics_before/goal_pose_w','diagnostics_after/goal_pose_w']
            arrays={k:tr[k][:] for k in keys}
            for tick in range(n):
                transition={}
                for key,value in arrays.items():
                    levels=key.split('/');d=transition
                    for level in levels[:-1]:d=d.setdefault(level,{})
                    d[levels[-1]]=np.asarray(value[tick])[None]
                if observe_transition(trigger,tick,transition) is not None:receipt=trigger.receipt();break
        rows.append(dict(role=role,seed=case['spec']['seed'],ticks=n,trigger=receipt))
summary={role:sum(x['role']==role and x['trigger'] is not None for x in rows) for role in 'AB'}
atomic_json(ROOT/'r02_post_subgoal_screen_replay.json',dict(utc=time.time(),rows=rows,summary=summary,profile=profile('post_subgoal'),physics_episodes=0,labels_added=0,scope='Existing development trajectories only; causal screen coverage, not expert recoverability or a physical counterfactual; no development labels enter training'))
print(json.dumps(summary))
