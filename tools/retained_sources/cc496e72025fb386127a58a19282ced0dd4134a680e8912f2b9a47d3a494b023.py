"""Native frontend helpers shared by research training and the course package.

The seed, label clock, full histories and CUDA placement retain their accepted
contracts. Importing this module starts no simulation or training.
"""
import torch
from .models.native_dp import NativePolicy
from .position_control import continuous_image_contract
from .continuous_vision import encode_dense
from .anchor_sampling import labels


def new_model(role,statistics):
    torch.manual_seed(2026111401)
    model=NativePolicy('I-HistoryDP',24,modality='G00')
    model.contract=continuous_image_contract('q_reached' if role=='A' else 'u_expert')
    for k,v in statistics.items():getattr(model,k).copy_(v)
    return model.cuda()



def supervised_conditions(model,record,*,episode=None,selected_anchors=None):
    """All frames update history; only actual legal target windows train DP."""
    if selected_anchors is not None:
        from visuotactile.anchor_sampling import validate_training_anchors
        selected_anchors=validate_training_anchors(record,selected_anchors)
        return encode_dense(model,record,episode=episode,selected_anchors=selected_anchors)
    c,a=(encode_dense(model,record) if episode is None else encode_dense(model,record,episode=episode))
    from visuotactile.anchor_sampling import planning_anchors
    permitted=planning_anchors(record).to(a.device)
    keep=torch.isin(a,permitted)
    if not keep.any():raise ValueError('No legal expert planning windows')
    return c[keep],a[keep]



def bind_geometry_supervision(objective, records):
    """Bind the same legal target windows and check every episode before updates."""
    from visuotactile.anchor_sampling import planning_anchors
    from visuotactile.anchor_continue import geometry_selection
    objective.supervision_records = records
    report = {}
    for identity, record in records.items():
        anchors = planning_anchors(record)
        _, valid = labels(record, anchors, 24)
        selected, row = geometry_selection(objective, [(identity, int(t)) for t in anchors],
            {identity: len(record['time'])}, 8091)
        committed = valid.detach().cpu() & (torch.arange(24)[None] < 12)
        if (selected & ~committed).any() or row['eligible_commit_count'] != int(committed.sum()):
            raise ValueError('Geometry and supervised commit population differ: ' + identity)
        report[identity] = row
    return report



@torch.no_grad()
def predict_on_native_clock(model, conditions, anchors):
    """Keep the online DDIM noise stream across unsupervised student prefixes.

    DDIM eta=0 consumes one initial Hx29 noise tensor per 5Hz replan. Skipped
    loss anchors still consume that draw, without unnecessary denoising.
    """
    ticks=anchors.detach().cpu().tolist()
    if (len(ticks)!=len(conditions) or not ticks or ticks!=sorted(set(ticks))
            or any(t<0 or t%12 for t in ticks)):
        raise ValueError('Expected increasing supervised anchors on the native planning clock')
    generator=torch.Generator(device=conditions.device).manual_seed(7091)
    cursor=0;plans=[]
    for index,tick in enumerate(ticks):
        while cursor<tick:
            torch.randn((1,model.horizon,29),device=conditions.device,generator=generator)
            cursor+=12
        plans.append(model.predict(conditions[index:index+1],generator,scheduler_index_mode='host'))
        cursor+=12
    return torch.cat(plans)

