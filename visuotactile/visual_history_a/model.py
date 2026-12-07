import torch
from ..visual_history_b.model import VisualHistoryPolicy as CommandPolicy
from ..dual_temporal import masked_group_mse

VERSION='visual_history_a_dino_rgbd_lags12_6_0_q87_h12_k3_reached_v1'

class VisualHistoryPolicy(CommandPolicy):
    """No new layers or initialization draws: only the supervised loss differs."""
    def loss(self,condition,target,valid,generator=None,weight=None,geometry=None):
        clean=torch.where(valid[...,None],target*self.action_scale+self.action_offset,0.)
        noise=torch.randn(clean.shape,device=clean.device,generator=generator)
        t=torch.randint(100,(len(clean),),device=clean.device,generator=generator)
        prediction=self.denoiser(self.noise.add_noise(clean,noise,t),t,global_cond=condition)
        base=masked_group_mse(prediction,clean,valid,weight)
        if geometry is None:raise ValueError('A requires aligned reached-state geometry supervision')
        auxiliary,parts=geometry['objective'].loss(prediction,target,valid,self.action_scale,self.action_offset,geometry)
        self.last_loss_parts={'joint':float(base.detach()),**parts}
        return base+auxiliary
