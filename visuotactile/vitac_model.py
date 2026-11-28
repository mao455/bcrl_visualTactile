"""Dimension adapter around the fixed author ACT/CVAE and cross-modal model."""
from types import SimpleNamespace
import torch
from third_party.vitacformer.detr.models.detr_vae import build


def make_model():
    args=SimpleNamespace(action_dim=29,qpos_dim=6*29,tactile_dim=30,num_queries=100,
                         camera_names=['fixed_high','fixed_side','wrist_rgbd'],use_tactile=True,
                         hidden_dim=512,dim_feedforward=3200,nheads=8,enc_layers=4,dec_layers=7,
                         dropout=.1,pre_norm=False,position_embedding='sine',backbone='resnet18',
                         lr_backbone=1e-5,masks=False,dilation=False)
    return build(args)


def forward(model,batch,*,teacher=False,posterior=True):
    return model(batch['qpos'],batch['image'],None,batch['tactile'],
                 actions=batch['actions'] if posterior else None,
                 is_pad=~batch['action_valid'] if posterior else None,
                 tactile_next=batch['future_tactile'] if teacher else None,
                 use_gt_tactile=teacher,tactile_future_valid=batch['future_valid'])


def losses(output,batch):
    action,_,(mu,logvar),tactile=output
    # Public fixed-version padding-zero means, with independent real time masks.
    l1=((action-batch['actions']).abs()*batch['action_valid'][...,None]).mean()
    tac=((tactile-batch['future_tactile']).abs()*batch['future_valid'][...,None]).mean()
    kl=(-.5*(1+logvar-mu.square()-logvar.exp())).sum(-1).mean() if mu is not None else l1*0.
    return dict(loss=l1+10*kl+tac,action_l1=l1,tactile_l1=tac,kl=kl)
