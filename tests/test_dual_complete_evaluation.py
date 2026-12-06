"""Native evaluation completion/masking and privileged metric semantics."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from visuotactile.dual_evaluation import EpisodeMetrics, failure_stage, run_native_batch, specifications, summarize


def transition(ticks, ends, *, success_lane=None):
    n=len(ticks);pose=torch.tensor([[0.,0.,.65,1.,0.,0.,0.]]).repeat(n,1)
    diag=dict(object_pose_w=pose,palm_body_pose_w=pose,goal_pose_w=pose,successes=torch.zeros(n,dtype=torch.long))
    after={k:v.clone() for k,v in diag.items()}
    if success_lane is not None:after['successes'][success_lane]=4
    reasons={k:torch.zeros(n,dtype=torch.bool) for k in ['fall','max_successes','hand_far','timeout']}
    for lane in ends:reasons['timeout'][lane]=True
    if success_lane is not None:reasons['timeout'][success_lane]=False;reasons['max_successes'][success_lane]=True
    return dict(step_id=torch.tensor(ticks),diagnostics_before=diag,diagnostics_after=after,
        object_contact_force_w=torch.zeros(n,2,5,3),native_keypoints_max_dist=torch.ones(n),
        target_after_rad=torch.zeros(n,29),actuator_substep_target_rad=torch.zeros(n,2,29),
        termination_reasons=reasons)


class Environment:
    num_envs=2;max_episode_length=10;env_max_goals=torch.tensor([4,4])
    def __init__(self):self.tick=0;self.research_packet={'tick':0}
    def step(self,command):
        # The short lane auto-resets; its next step_id returns to zero while
        # the still-running lane continues its original episode.
        t=self.tick;self.tick+=1
        ticks=[t if t<3 else t-3,t]
        ends=[0] if t==2 else [1] if t==5 else []
        self.last_transition=transition(ticks,ends,success_lane=1 if t==5 else None)
        terminated=torch.tensor([False,t==5]);truncated=torch.tensor([t==2,False])
        self.research_packet={'tick':self.tick}
        return None,None,terminated,truncated,None


class Controller:
    def __init__(self):self.active=[];self.observed=[];self.resets=[]
    def act(self,packet,active):self.active.append(list(active));return torch.zeros(2,29)
    def observe_execution(self,transition,active):self.observed.append(list(active))
    def reset(self,lane):self.resets.append(lane)


def test_full_episode_native_terminal_and_lane_autoreset_mask():
    env=Environment();controller=Controller()
    results=run_native_batch(env,controller,specifications('train')[:2],lease=SimpleNamespace(check=lambda:None))
    assert [r['control_ticks'] for r in results]==[3,6]
    assert [r['strict_success'] for r in results]==[False,True]
    assert results[0]['terminal']['reasons']['timeout']
    assert results[1]['terminal']['reasons']['max_successes']
    assert controller.active==[[0,1]]*3+[[1]]*3
    assert controller.active==controller.observed
    assert controller.resets==[0,1]
    assert results[1]['maximum_command_to_pd_error_rad']==0


def test_illegal_lane_can_be_excluded_before_first_policy_action():
    env=Environment();controller=Controller()
    rows=run_native_batch(env,controller,specifications('train')[:2],
        lease=SimpleNamespace(check=lambda:None),active=[1])
    assert len(rows)==1 and rows[0]['strict_success']
    assert controller.active==[[1]]*6


def test_nonterminal_and_duplicate_transition_are_rejected():
    metric=EpisodeMetrics(specifications()[0])
    with pytest.raises(ValueError,match='Incomplete'):metric.result()
    tr=transition([0],[])
    metric.observe(tr,0,torch.zeros(29),cycle_s=.1,inference_s=.04,simulation_s=.06,terminated=False,truncated=False)
    with pytest.raises(ValueError,match='Skipped'):metric.observe(tr,0,torch.zeros(29),cycle_s=.1,inference_s=.04,simulation_s=.06,terminated=False,truncated=False)


def test_registered_opened_only_and_stage_denominators():
    specs=specifications();assert len(specs)==12
    assert not any(291203200<=s['seed']<=291203231 for s in specs)
    with pytest.raises(ValueError):specifications('final')
    base=dict(cohort='development',legal=True,held12=True,held_near_hole60=True,
        first_native15mm_gate=False,native_cumulative10_first_subgoal=False,
        strict_success=False,terminal=dict(reasons=dict(timeout=True)))
    base['failure_stage']=failure_stage(base)
    invalid=dict(cohort='development',legal=False,failure_stage='illegal_initialization')
    summary=summarize([base,invalid])['development']
    assert summary['attempts']==2 and summary['legal']==1
    assert summary['rates_all_attempts']['held12']==.5
    assert summary['rates_legal']['held12']==1
    assert summary['held_to_near60']==1
    assert summary['failure_stages']=={'near60_before_15mm':1,'illegal_initialization':1}


def test_real_stage_history_uses_two_substeps_and_native_goal_counter():
    metric=EpisodeMetrics(specifications('train')[0])
    for tick in range(65):
        tr=transition([tick],[0] if tick==64 else [],success_lane=0 if tick==64 else None)
        if tick>=48:
            tr['diagnostics_after']['object_pose_w'][0,2]=.68
            tr['object_contact_force_w'][0,:,0:2,0]=.2
            tr['native_keypoints_max_dist'][0]=.05 if tick<60 else .014
        metric.observe(tr,0,torch.zeros(29),cycle_s=.1,inference_s=.04,simulation_s=.06,
            terminated=tick==64,truncated=False)
    row=metric.result()
    assert row['first_held_tick']==59
    assert row['first_held_near_hole60_tick']==59
    assert row['first_native15mm_gate_tick']==60
    assert row['first_native_subgoal_tick']==64
    assert row['strict_success'] and row['failure_stage']=='success'
    assert row['latency']['complete_cycle']['p50_ms']==100
