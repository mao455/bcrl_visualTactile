"""Explicit source-time indexing, segment-safe labels and overlap accounting."""
import torch


def history_indices(ticks, offsets, length):
    ticks=torch.as_tensor(ticks,dtype=torch.long)
    offsets=torch.as_tensor(offsets,dtype=torch.long,device=ticks.device)
    if ((ticks<0)|(ticks>=length)).any() or (offsets>0).any():
        raise ValueError('Only actual current/past observations are allowed')
    index=ticks[:,None]+offsets
    return index.clamp(0,length-1), index>=0


def action_windows(record, anchors, horizon, *, offset=0):
    mask=record['supervision_mask']; segment=record['control_segment']
    anchors=torch.as_tensor(anchors,dtype=torch.long,device=mask.device)
    if ((anchors<0)|(anchors>=len(mask))).any() or not mask[anchors].all():
        raise ValueError('Every training start must be a legal executed expert action')
    index=anchors[:,None]+offset+torch.arange(horizon,device=mask.device)
    safe=index.clamp(0,len(mask)-1)
    valid=(index>=0)&(index<len(mask))&mask[safe]&(segment[safe]==segment[anchors,None])
    # A gap or segment boundary ends that contiguous supervised future.
    right=index>=anchors[:,None]
    future=torch.where(right,valid,True).long().cumprod(-1).bool()
    valid &= future
    return record['u'][safe],valid,index


def overlap_weights(record,horizon,*,offset=0):
    anchors=record['supervision_mask'].nonzero().flatten()
    _,valid,index=action_windows(record,anchors,horizon,offset=offset)
    counts=torch.zeros(len(record['time']),dtype=torch.long)
    counts.scatter_add_(0,index[valid].cpu(),torch.ones(int(valid.sum()),dtype=torch.long))
    weights=torch.where(valid,1/counts[index.clamp(0,len(counts)-1)].clamp_min(1),0.)
    return anchors,weights,counts


def masked_group_mse(prediction,target,valid,weight=None):
    weights=valid.float() if weight is None else valid.float()*weight
    error=(prediction-target).square()
    value=.5*error[...,:7].mean(-1)+.5*error[...,7:29].mean(-1)
    return (value*weights).sum()/weights.sum().clamp_min(1e-12)
