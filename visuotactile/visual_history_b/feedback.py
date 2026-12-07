"""Original all-tick tactile/visual/motion feedback trunk, trained from scratch."""
import torch
from ..models.native_dp import TargetResidual
from ..position_control import REACHABLE_POSITION_EXECUTION
from ..execution_learning import SPAN_PROJECTION_FY_LOSS
from ..residual_output import REACHABLE_CENTERED_OUTPUT
from ..models.native_dp import CURRENT_WEIGHT_RESIDUAL_HISTORY_VERSION


def new_feedback(statistics):
    statistics=dict(statistics)
    if 'command_scale' in statistics:
        statistics.update(action_scale=statistics['command_scale'],action_offset=statistics['command_offset'])
    model=TargetResidual({k:torch.as_tensor(statistics[k]) for k in ('robot_mean','robot_std','action_scale','action_offset')},
        torch.ones(29),execution_adapter=REACHABLE_POSITION_EXECUTION,loss_contract=SPAN_PROJECTION_FY_LOSS,
        output_contract=REACHABLE_CENTERED_OUTPUT,history_contract=dict(version=CURRENT_WEIGHT_RESIDUAL_HISTORY_VERSION),horizon=12)
    # All original trunk parameters train. No local adapter, distance gate or inherited weight.
    return model


def inputs(record,visual,plans,cursors,start=0,stop=None):
    stop=len(record['time']) if stop is None else stop;n=stop-start;h=12
    cursor=cursors[start:stop];indices=cursor[:,None]+torch.arange(h,device=cursor.device)
    remaining=plans[start:stop].gather(1,indices.clamp_max(h-1)[...,None].expand(-1,-1,29))
    previous=record['u'].new_zeros(n,29)
    has_previous=torch.arange(start,stop,device=cursor.device)>0
    before=(torch.arange(start,stop,device=cursor.device)-1).clamp_min(0)
    previous[has_previous]=plans[before[has_previous],cursors[before[has_previous]]]
    return dict(robot=record['robot'][start:stop][None],visual=visual[start:stop][None],
        plans=remaining[None],plan_valid=(indices<h)[None],plan_cursor=cursor[None],
        previous_nominal=previous[None],previous_nominal_valid=has_previous[None],
        valid=torch.ones(1,n,dtype=torch.bool,device=cursor.device),
        tactile={k:v[2*start:2*stop][None] for k,v in record['tactile'].items()},
        tactile_valid=record['tactile_valid'][2*start:2*stop][None])
