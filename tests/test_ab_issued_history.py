"""Closed-loop history regression. No checkpoints, CUDA or Isaac required."""
import pytest
import torch

from visuotactile.dual_deployment import SensorController


class Front:
    output_dim = 29
    def observe(self, *args):
        return None

    def condition(self, *args):
        return None

    def predict(self, condition, noise):
        return torch.zeros_like(noise)

    def readout(self, *args, **kwargs):
        return torch.zeros(1, 512)


class Feedback:
    def __init__(self, proposal):
        self.proposal = proposal

    def __call__(self, inputs, state):
        self.robot = inputs["robot"][0, 0].clone()
        return None, state

    def compose_chain(self, nominal, *args, **kwargs):
        return {"u_pre": torch.full_like(nominal, self.proposal)}


def packet(tick, previous):
    stamp = torch.tensor([tick / 60.0])
    return dict(
        step_id=torch.tensor([tick]), episode_id=torch.tensor([0]), time_s=stamp,
        actuator_target_rad=previous, proprio=torch.zeros(1, 58),
        finger_joint_position_rad=torch.zeros(1, 2, 29),
        contact_time_s=stamp[:, None].expand(1, 2), contact_valid=torch.tensor([True]),
        contact_substeps_local_N=torch.zeros(1, 2, 5, 3),
        contact_substeps_w_N=torch.zeros(1, 2, 5, 3),
        finger_position_base_m=torch.zeros(1, 2, 5, 3),
        finger_rotation_base=torch.zeros(1, 2, 5, 3, 3),
        camera_time_s=stamp[:, None].expand(1, 3), camera_valid=torch.ones(1, 3, dtype=torch.bool),
        image=torch.zeros(1, 3, 3, 1, 1), depth_m=torch.zeros(1, 3, 1, 252, 448),
        depth_valid=torch.ones(1, 3, 1, 252, 448, dtype=torch.bool),
    )


@pytest.mark.parametrize("method", ["visual_history_a", "visual_history_a1", "visual_history_a2", "visual_history_b"])
@pytest.mark.parametrize("case", ["clipped", "fallback", "unclipped", "override"])
def test_issued_history(method, case):
    ctrl = SensorController.__new__(SensorController)
    ctrl.c = dict(method=method, seed=42)
    ctrl.device, ctrl.lanes = "cpu", {}
    ctrl.limits = torch.tensor([[-2., 2.]] * 29)
    ctrl.model, ctrl.dino = Front(), lambda rgb: None
    ctrl.model.output_dim = 58 if method=='visual_history_a2' else 29
    ctrl.backend = Feedback(0.0005 if case == "unclipped" else 0.1)
    sent = ctrl.act(packet(0, torch.zeros(1, 29)))
    assert torch.count_nonzero(ctrl.backend.robot[116:177]) == 0
    if case != "unclipped":
        assert (sent < 0.1).all()
    issued = -sent if case == "override" else sent
    applied = issued * 0.5 if case == "override" else issued
    receipt = {"target_after_rad": applied.clone()}
    if case != "fallback":
        receipt["position_requested_rad"] = issued.clone()
    ctrl.observe_execution(receipt)
    ctrl.act(packet(1, applied))
    row = ctrl.backend.robot
    torch.testing.assert_close(row[116:145], issued[0], rtol=0, atol=1e-7)
    torch.testing.assert_close(row[145:174], applied[0], rtol=0, atol=1e-7)
    torch.testing.assert_close(row[174:176], torch.full((2,), 1/60))
    assert row[176].item() == 1


def test_projection_can_reverse_the_hand_increment_for_a_perfect_state_label():
    from tools.tight_ab_oracle_check import probe
    row = torch.zeros(2, 178)
    row[:, 58:87] = 1.0
    u = torch.ones(2, 29)
    u[:, 7:] = 1.02
    q = torch.ones_like(u)
    q[:, 7:] = 0.90
    q[0] = float("nan")  # A masked prefix must not enter the comparison.
    report = probe([dict(robot=row, supervision_mask=torch.tensor([False, True]),
                         q_reached=q, u_expert=u, joint_limits=torch.tensor([[-2., 2.]] * 29))])
    assert report["supervised_ticks"] == 1
    assert report["arm"]["both_moving_joint_ticks"] == 0
    hand = report["hand"]
    assert hand["opposite_direction_joint_ticks"] == hand["both_moving_joint_ticks"] == 22
    assert hand["B_projected_u_vs_u_max_abs_rad"] == 0.
    assert hand["A_projected_q_vs_u_mae_rad"] == pytest.approx(0.02 + 2/60, abs=1e-6)


def controller():
    ctrl=SensorController.__new__(SensorController)
    ctrl.c=dict(method='visual_history_b',seed=42)
    ctrl.device,ctrl.lanes='cpu',{}
    ctrl.limits=torch.tensor([[-2.,2.]]*29)
    ctrl.model,ctrl.dino=Front(),lambda rgb:None
    ctrl.backend=Feedback(.1)
    return ctrl


def test_mutable_receipt_does_not_rewrite_saved_history():
    ctrl=controller();sent=ctrl.act(packet(0,torch.zeros(1,29)))
    issued=sent.clone();applied=sent.clone()
    ctrl.observe_execution(dict(position_requested_rad=issued,target_after_rad=applied))
    issued.fill_(99);applied.fill_(99);sent.fill_(99)
    assert ctrl.lanes[0]['previous'][0].max()<.1
    assert ctrl.lanes[0]['previous'][1].max()<.1


def test_invalid_receipt_preserves_pending_and_lane_reset_is_independent():
    ctrl=controller();p=packet(0,torch.zeros(1,29))
    p={k:v.expand(2,*v.shape[1:]).clone() for k,v in p.items()}
    sent=ctrl.act(p);bad=sent.clone();bad[1,0]=float('nan')
    with pytest.raises(ValueError,match='Invalid native execution receipt'):
        ctrl.observe_execution(dict(target_after_rad=bad))
    assert all('pending' in s for s in ctrl.lanes.values())
    ctrl.observe_execution(dict(target_after_rad=sent))
    saved=ctrl.lanes[1];ctrl.reset(0)
    ctrl.act(p,active=[0])
    assert ctrl.lanes[1] is saved and ctrl.lanes[0]['previous'] is None
    assert 'pending' not in saved


def test_runtime_pairing_and_command_diagnostic_scope():
    from tools.tight_ab_selection import paired
    from visuotactile.dual_runtime import CONTROLLER_RUNTIME
    from visuotactile.execution_diagnostics import CommandDiagnostics
    old=dict(episodes=[]);new=dict(episodes=[],registration=dict(controller_runtime=CONTROLLER_RUNTIME))
    with pytest.raises(ValueError,match='different controller runtimes'):paired(old,new)
    assert paired(old,new,allow_runtime_change=True)['runtime_change_diagnostic']
    meter=CommandDiagnostics();zeros=torch.zeros(29)
    meter.observe(dict(proposal=zeros+.1,submitted=zeros+.02,issued=zeros+.01,applied=zeros),contact=True)
    result=meter.result()['groups']
    assert result['contact/hand/projection']['mean_abs_rad']==pytest.approx(.08)
    assert result['all/arm/legacy_history']['mean_abs_rad']==pytest.approx(.09)
    assert result['all/hand/projection']['changed_tick_fraction']==1
    assert not any(k.startswith('no_contact') for k in result)
