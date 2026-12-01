"""Causal expert diagnostics must not depend on later episode minima."""
import numpy as np
import torch
from visuotactile.vitac_retreat import RetreatScreen,validate_diagnostic


def transition(key,z=.64,stage=0):
    pose=torch.tensor([[0.,0.,z,1.,0.,0.,0.]])
    goal=torch.tensor([[0.,0.,.7,1.,0.,0.,0.]])
    d=dict(object_pose_w=pose,successes=torch.tensor([stage]),goal_pose_w=goal)
    return dict(diagnostics_before=d,diagnostics_after=d,object_contact_force_w=torch.ones(1,2,5,3),native_keypoints_max_dist=torch.tensor([key]))


def test_causal_retreat_is_next_action_and_never15_blocks_takeover():
    s=RetreatScreen()
    for t in range(48):assert s.observe(t,transition(.12)) is None
    for t in range(48,70):assert s.observe(t,transition(.055,z=.68)) is None
    assert s.observe(70,transition(.059,z=.68)) is None
    assert s.observe(71,transition(.059,z=.68)) is None
    assert s.observe(72,transition(.059,z=.68))==73
    assert s.receipt()['trigger']['scheduled_action_tick']==73
    prior=s.receipt()['trigger'].copy()
    for t in range(73,80):s.observe(t,transition(.025,z=.68))
    assert s.receipt()['trigger']==prior
    s=RetreatScreen()
    for t in range(48):s.observe(t,transition(.12))
    for t in range(48,70):s.observe(t,transition(.014,z=.68))
    for t in range(70,80):assert s.observe(t,transition(.059,z=.68)) is None


def test_diagnostic_mode_rejects_tests_and_training_capture():
    import pytest
    value=dict(version='retreat_shadow_v1',takeover=False,record_substeps=True)
    plan=dict(kind='autonomous',test_used=False,pairs={'V':dict(policy_kind='vitacformer')})
    validate_diagnostic(value,plan)
    with pytest.raises(ValueError):validate_diagnostic(value,dict(plan,test_used=True))
    with pytest.raises(ValueError):validate_diagnostic(value,dict(plan,kind='takeover'))
