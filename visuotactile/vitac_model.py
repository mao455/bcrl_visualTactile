"""Local dimensions and batch keys; author ACTPolicy owns model, loss and AdamW."""
from third_party.vitacformer.policy import ACTPolicy
from third_party.vitacformer.imitate_episodes import forward_pass


def policy_config(decoder_readout=0, **overrides):
    return dict(action_dim=29,qpos_dim=174,tactile_dim=30,num_queries=100,
        camera_names=['fixed_high','fixed_side','wrist_rgbd'],use_tactile=True,
        hidden_dim=512,dim_feedforward=3200,nheads=8,enc_layers=4,dec_layers=7,
        dropout=.1,pre_norm=False,position_embedding='sine',backbone='resnet18',
        lr=1e-4,lr_backbone=1e-5,weight_decay=1e-4,masks=False,dilation=False,
        kl_weight=10,decoder_readout=decoder_readout)|overrides


def make_policy(decoder_readout=0, **overrides):
    return ACTPolicy(policy_config(decoder_readout,**overrides))


def make_model(decoder_readout=0):
    return make_policy(decoder_readout).model


def forward(policy,batch,*,teacher=False,posterior=True):
    data=dict(image=batch['image'],lowdim=batch['qpos'].reshape(-1,6,29),action=batch['actions'],
        action_mask=~batch['action_valid'],tactile=batch['tactile'].reshape(-1,18,30),
        tactile_next=batch['future_tactile'],tactile_valid=batch['future_valid'])
    return forward_pass(data,policy,None,batch['qpos'].device,True,
        use_gt_tactile=teacher,already_normalized=True,posterior=posterior)
