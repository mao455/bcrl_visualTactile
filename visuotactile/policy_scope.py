"""Explicit expert permission boundary for native autonomous workers."""
from contextlib import contextmanager
import time
from visuotactile.training_resources import atomic_json

@contextmanager
def no_expert_scope(output, lanes):
    """Supply an inert protocol stub; never load an expert network or execute it."""
    import torch
    from visuotactile import expert,queued_rollout
    old_factory=expert.create_expert; old_actor=queued_rollout.expert_actor_input
    class NoExpert:
        is_rnn=False
        def reset(self): pass
        def get_action(self,*args,**kwargs): raise RuntimeError('Expert actions forbidden in autonomous evaluation')
    stub=NoExpert()
    def blocked_factory(*args,**kwargs):
        atomic_json(output/'expert_disabled.json',dict(expert_permission=False,network_loaded=False,
            player='inert reset-only protocol stub',expert_action_calls=0,utc=time.time()))
        return stub,None
    expert.create_expert=blocked_factory
    queued_rollout.expert_actor_input=lambda teacher,player: torch.zeros((lanes,1),device='cpu')
    try: yield
    finally:
        expert.create_expert=old_factory; queued_rollout.expert_actor_input=old_actor

