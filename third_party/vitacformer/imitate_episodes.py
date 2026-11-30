"""Extracted from fixed author imitate_episodes.py; normalized local batch translation only."""
import torch
from .policy import ACTPolicy

def make_policy(policy_class, policy_config):
    if policy_class == 'ACT':
        policy = ACTPolicy(policy_config)
    else:
        raise NotImplementedError
    return policy

def make_optimizer(policy_class, policy):
    if policy_class == 'ACT':
        optimizer = policy.configure_optimizers()
    elif policy_class == 'CNNMLP':
        optimizer = policy.configure_optimizers()
    else:
        raise NotImplementedError
    return optimizer

def forward_pass(
    data,
    policy,
    normalizer,
    device,
    use_tactile,
    use_gt_tactile=None,
    already_normalized=False,
    posterior=True,
):
    image_data = data["image"]               # [B, N_cam, 3, H, W]
    qpos_data = data["lowdim"]               # [B, T1, D1]
    action_data = data["action"]            # [B, T, D_action]
    is_pad = data["action_mask"]            # [B, T]

    # Our dataset fits train-only statistics and normalizes exactly once.
    if not already_normalized:
        raise ValueError('Use the local dataset normalization contract explicitly')
    qpos_data_norm = qpos_data.flatten(1)
    action_data_norm = action_data

    # move to device
    qpos_data_norm = qpos_data_norm.to(device)
    image_data = image_data.to(device)
    action_data_norm = action_data_norm.to(device)
    is_pad = is_pad.to(device)

    if use_tactile:
        if use_gt_tactile is None:
            raise ValueError(
                'use_gt_tactile must be specified for tactile training/evaluation'
            )
        tactile = data["tactile"]                          # [B, T2, D2]
        tactile_norm = tactile  # normalize
        B, T2, D2 = tactile_norm.shape
        tactile_norm = tactile_norm.view(B, T2 * D2)                # → [B, T2 * D2]
        tactile_norm = tactile_norm.to(device)                     

        tactile_next = data["tactile_next"]                          # [B, T2, D2]
        tactile_next_norm = tactile_next  # normalize
        tactile_next_norm = tactile_next_norm.to(device)                     
        return policy(
            qpos_data_norm,
            image_data,
            action_data_norm,
            is_pad,
            device,
            tactile_norm,
            tactile_next_norm,
            use_gt_tactile=use_gt_tactile,
            tactile_future_valid=data["tactile_valid"].to(device),
            posterior=posterior,
        )

    return policy(qpos_data_norm, image_data, action_data_norm, is_pad, device)
