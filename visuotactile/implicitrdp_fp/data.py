"""Slot i -> refresh r-1+i; action u[t]-q[r], auxiliary force F[t+1]."""
import torch
from ..dual_temporal import action_windows


def sample(trajectory,r,*,known_until=None,supervise=True):
    d=trajectory.data;n=len(trajectory)
    if not 0<=r<n:raise IndexError('Invalid refresh')
    slow_index=torch.tensor([max(0,r-1),r]);slow_valid=torch.tensor([r>0,True])
    images=torch.stack([trajectory.frame(int(t))['rgb'] for t in slow_index])
    images[~slow_valid]=0
    index=r-1+torch.arange(16);safe=index.clamp(0,n-1)
    arrived=(index>=0)&(index<n)
    if known_until is not None:arrived &= index<=known_until
    force_valid=d['force_valid'][safe]&arrived[:,None]
    result=dict(rgb=images,slow_q=d['q'][slow_index],slow_force=d['force'][slow_index],
        slow_force_valid=d['force_valid'][slow_index]&slow_valid[:,None],slow_valid=slow_valid,
        slow_camera_valid=d['camera_valid'][slow_index]&slow_valid[:,None],
        force=torch.where(force_valid,d['force'][safe],0.),force_valid=force_valid,
        anchor=d['q'][r],slot_times=index)
    if supervise:
        actions,valid,_=action_windows(d,torch.tensor([r]),16,offset=-1)
        next_index=index+1;next_safe=next_index.clamp(0,n-1)
        fm=d['force_valid'][next_safe]&(next_index>=0)[:,None]&(next_index<n)[:,None]&valid[0,:,None]
        result['target']=torch.cat((actions[0]-d['q'][r],d['force'][next_safe]),-1)
        result['target_valid']=torch.cat((valid[0,:,None].expand(-1,29),fm),-1)
    return result


def collate(samples,device):
    return {k:torch.stack([s[k] for s in samples]).to(device) for k in samples[0]}
