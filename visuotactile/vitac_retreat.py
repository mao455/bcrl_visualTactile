"""Opt-in diagnostic screen. Truth and expert output never enter V or its selector."""
import numpy as np


def validate_diagnostic(value,plan):
    if value != dict(version='retreat_shadow_v1',takeover=value.get('takeover'),record_substeps=True) or type(value['takeover']) is not bool:
        raise ValueError('Exact diagnostic profile required')
    if plan['kind']!='autonomous' or plan['test_used'] is not False or any(p.get('policy_kind')!='vitacformer' for p in plan['pairs'].values()):
        raise ValueError('Development-only V diagnostics; no collection/admission')


class RetreatScreen:
    """Preregistered causal3mm/3tick retreat after held60, with no15/fallback."""
    def __init__(self):
        self.rows=[];self.near=False;self.ever15=False;self.minimum=float('inf');self.confirm=0;self.trigger=None;self.goal=None
    def observe(self,tick,tr):
        def get(path):
            a=tr
            for k in path.split('/'):a=a[k]
            return a[0].detach().cpu().numpy()
        assert tick==len(self.rows)
        obj=get('diagnostics_after/object_pose_w');force=get('object_contact_force_w')
        key=float(get('native_keypoints_max_dist'));stage=int(get('diagnostics_before/successes'))
        target=get('diagnostics_before/goal_pose_w');after=get('diagnostics_after/goal_pose_w')
        changed=self.goal is not None and not np.array_equal(self.goal,target)
        if changed:self.near=False;self.ever15=False;self.minimum=float('inf');self.confirm=0
        self.goal=target.copy()
        self.rows.append(dict(z=float(obj[2]),fingers=int((np.linalg.norm(force,axis=-1)>.1).sum(-1).min()),key=key))
        held=False
        if len(self.rows)>=48:
            base=float(np.median([r['z'] for r in self.rows[24:48]]))
            held=all(r['fingers']>=2 and r['z']>=base+.02 for r in self.rows[-12:])
        unchanged=np.array_equal(target,after) and stage==int(get('diagnostics_after/successes'))
        if stage==0 and unchanged:
            self.ever15|=bool(np.float32(key)<=np.float32(.015))
            if held and key<=.060:self.near=True
            if self.near:self.minimum=min(self.minimum,key)
        eligible=stage==0 and unchanged and self.near and held and not self.ever15 and key>=self.minimum+.003
        self.confirm=self.confirm+1 if eligible else 0
        if self.trigger is None and self.confirm>=3:
            self.trigger=dict(completed_tick=tick+1,scheduled_action_tick=tick+1,key_m=key,past_minimum_m=self.minimum,held12=held)
            return tick+1
        return None
    def receipt(self):
        return dict(rule='past-only held60,never15,held12,3mm above same-target running minimum for3ticks; next action',trigger=self.trigger,observed=len(self.rows),no_fallback=True,future_used=False,data_admission=False)
