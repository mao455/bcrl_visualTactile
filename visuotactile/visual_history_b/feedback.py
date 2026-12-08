"""Original all-tick tactile/visual/motion feedback trunk, trained from scratch."""
import torch
from ..models.native_dp import TargetResidual
from ..position_control import REACHABLE_POSITION_EXECUTION
from ..execution_learning import SPAN_PROJECTION_FY_LOSS
from ..residual_output import REACHABLE_CENTERED_OUTPUT,REACHABLE_PREVIOUS_TARGET_OUTPUT
from ..models.native_dp import CURRENT_WEIGHT_RESIDUAL_HISTORY_VERSION


class IndependentGeometryFeedback(TargetResidual):
    """A1: geometric intent conditions a controller anchored only at actual p."""
    version='target_independent_geometry60_a1_v1'
    plan_input_gradients=True

    def __init__(self,statistics):
        required=('command_scale','command_offset','action_scale','action_offset')
        if any(key not in statistics for key in required):
            raise ValueError('A1 requires separate reached-state plan and command statistics')
        values={k:torch.as_tensor(statistics[k]) for k in ('robot_mean','robot_std')}
        values.update(action_scale=torch.as_tensor(statistics['command_scale']),
                      action_offset=torch.as_tensor(statistics['command_offset']))
        super().__init__(values,torch.ones(29),execution_adapter=REACHABLE_POSITION_EXECUTION,
            loss_contract=SPAN_PROJECTION_FY_LOSS,output_contract=REACHABLE_PREVIOUS_TARGET_OUTPUT,
            history_contract=dict(version=CURRENT_WEIGHT_RESIDUAL_HISTORY_VERSION),horizon=12)
        for name,source in (('plan_scale','action_scale'),('plan_offset','action_offset')):
            value=torch.as_tensor(statistics[source],dtype=torch.float32).detach().cpu().clone()
            if value.shape!=(29,) or not torch.isfinite(value).all() or (name=='plan_scale' and (value<=0).any()):
                raise ValueError('Invalid reached-state plan statistics')
            self.register_buffer(name,value)

    def architecture(self):
        result=super().architecture()
        result.update(control_anchor='actual pre-action actuator target p_t',
                      formula='P_t(p_t + reachable_span_t * raw)',
                      plan_normalization='reached-state training statistics',
                      command_normalization='expert executed-target training statistics',
                      correction_origin='actual pre-action actuator target p_t')
        return result


def new_feedback(statistics,*,method='visual_history_b'):
    if method=='visual_history_a1':return IndependentGeometryFeedback(statistics)
    if method not in ('visual_history_a','visual_history_b','visual_history_a2'):
        raise ValueError('Unknown feedback method')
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
