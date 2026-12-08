"""Numeric execution diagnostics only; never supplied as student observations."""
import torch


class CommandDiagnostics:
    tolerance = 1e-6

    def __init__(self):
        self.groups = {}

    def observe(self, values, *, contact):
        tensors = torch.stack([values[k].detach().cpu().double() for k in ('proposal','submitted','issued','applied')])
        if tensors.shape != (4,29) or not torch.isfinite(tensors).all():
            raise ValueError('Invalid execution diagnostics')
        proposal, submitted, issued, applied = tensors
        differences = dict(projection=proposal-submitted,
                           legacy_history=proposal-issued,
                           takeover=issued-submitted,
                           executor=issued-applied)
        if 'control_anchor' in values:
            differences['backend_correction']=proposal-values['control_anchor'].detach().cpu().double()
        for phase in ('all', 'contact' if contact else 'no_contact'):
            for group, section in (('arm',slice(0,7)),('hand',slice(7,29))):
                for name, delta in differences.items():
                    key='/'.join((phase,group,name))
                    row=self.groups.setdefault(key,dict(ticks=0,joint_ticks=0,changed_ticks=0,changed_joint_ticks=0,absolute_sum=0.,squared_sum=0.,maximum_abs_rad=0.))
                    d=delta[section].abs();changed=d>self.tolerance
                    row['ticks']+=1;row['joint_ticks']+=d.numel()
                    row['changed_ticks']+=int(changed.any());row['changed_joint_ticks']+=int(changed.sum())
                    row['absolute_sum']+=float(d.sum());row['squared_sum']+=float(d.square().sum())
                    row['maximum_abs_rad']=max(row['maximum_abs_rad'],float(d.max()))

    def result(self):
        return dict(scope='proposal/submitted/receipt/applied; legacy_history is hypothetical old input error on the corrected rollout, not a legacy rollout',
                    contact_rule='after-transition object contact force norm > 0.001 N; diagnostic only',
                    tolerance_rad=self.tolerance,
                    groups={k:dict(**{n:v for n,v in r.items() if n not in ('absolute_sum','squared_sum')},
                                   mean_abs_rad=r['absolute_sum']/r['joint_ticks'],
                                   rms_rad=(r['squared_sum']/r['joint_ticks'])**.5,
                                   changed_tick_fraction=r['changed_ticks']/r['ticks']) for k,r in self.groups.items()})
