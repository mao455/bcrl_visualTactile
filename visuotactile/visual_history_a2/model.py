"""A2 jointly denoises executed command y and measured reached state z.

The two halves share diffusion and the unchanged B observation encoder. They
retain independent physical affines and arm/hand reductions. Geometry is a
loss-only operation on z; it is never a clean future observation condition.
"""
import torch
from ..visual_history_b.model import VisualHistoryPolicy as CommandPolicy
from ..dual_temporal import masked_group_mse

VERSION='visual_history_a2_dino_rgbd_lags12_6_0_q87_h12_k3_joint_y_z58_v1'
STATISTIC_KEYS=('command_scale','command_offset','reached_scale','reached_offset')


def split_prediction(prediction):
    """Return independently generated physical y, z without copying a 29D head."""
    if prediction.ndim<2 or prediction.shape[-1]!=58:
        raise ValueError('A2 prediction must contain ordered command29 + reached29')
    return prediction[...,:29],prediction[...,29:]


def joint_labels(commands,reached):
    if commands.shape!=reached.shape or commands.shape[-1]!=29:
        raise ValueError('A2 labels require aligned command29 and reached29')
    return torch.cat((commands,reached),-1)


class VisualHistoryPolicy(CommandPolicy):
    output_dim=58

    def __init__(self,statistics=None):
        values={} if statistics is None else dict(statistics)
        if statistics is not None and not all(k in values for k in STATISTIC_KEYS):
            raise ValueError('A2 requires independent command/reached training statistics')
        for name in STATISTIC_KEYS:
            default=torch.ones(29) if name.endswith('scale') else torch.zeros(29)
            value=torch.as_tensor(values.get(name,default),dtype=torch.float32)
            if value.shape!=(29,) or not torch.isfinite(value).all():
                raise ValueError(f'Invalid A2 statistic: {name}')
            if name.endswith('scale') and not (value>0).all():
                raise ValueError(f'A2 affine scales must be positive: {name}')
            values[name]=value
        # These are the diffusion affine only. The command/state affines remain
        # explicit; feedback must receive command_scale, never this 58D vector.
        combined_scale=joint_labels(values['command_scale'],values['reached_scale'])
        combined_offset=joint_labels(values['command_offset'],values['reached_offset'])
        for name,expected in [('action_scale',combined_scale),('action_offset',combined_offset)]:
            if name in values and not torch.equal(torch.as_tensor(values[name]),expected):
                raise ValueError('A2 joint affine does not match independent halves')
            values[name]=expected
        super().__init__(values)
        for name in STATISTIC_KEYS:self.register_buffer(name,values[name].clone())

    def x0_loss(self,prediction,target,valid,*,weight=None,geometry=None):
        """Direct x0 terms, exposed to audit output-slice and mask gradients."""
        if prediction.shape!=target.shape or target.shape[-1]!=58 or target.shape[:-1]!=valid.shape:
            raise ValueError('A2 loss expects prediction/target [B,H,58] and valid [B,H]')
        if geometry is None:raise ValueError('A2 requires aligned reached-state geometry supervision')
        command,reached=split_prediction(prediction)
        target_command,target_reached=split_prediction(target)
        clean_command=torch.where(valid[...,None],target_command*self.command_scale+self.command_offset,0.)
        clean_reached=torch.where(valid[...,None],target_reached*self.reached_scale+self.reached_offset,0.)
        command_joint=masked_group_mse(command,clean_command,valid,weight)
        reached_joint=masked_group_mse(reached,clean_reached,valid,weight)
        auxiliary,parts=geometry['objective'].loss(reached,target_reached,valid,
            self.reached_scale,self.reached_offset,geometry)
        self.last_loss_parts=dict(command_joint=float(command_joint.detach()),
            reached_joint=float(reached_joint.detach()),**parts)
        return command_joint+reached_joint+auxiliary

    def loss(self,condition,target,valid,generator=None,weight=None,geometry=None):
        if target.shape[-1]!=58:raise ValueError('A2 diffusion labels must contain command29 + reached29')
        clean=torch.where(valid[...,None],target*self.action_scale+self.action_offset,0.)
        noise=torch.randn(clean.shape,device=clean.device,generator=generator)
        timestep=torch.randint(100,(len(clean),),device=clean.device,generator=generator)
        prediction=self.denoiser(self.noise.add_noise(clean,noise,timestep),timestep,global_cond=condition)
        return self.x0_loss(prediction,target,valid,weight=weight,geometry=geometry)

    @staticmethod
    def command_prediction(prediction):
        return split_prediction(prediction)[0]

    @staticmethod
    def reached_prediction(prediction):
        return split_prediction(prediction)[1]
