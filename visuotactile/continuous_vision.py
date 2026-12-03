"""Batch only independent visual work; preserve every native history update.

All operations retain the established NativePolicy parameterization. The batch
axis is frame/view, never an attention axis mixing future observed frames.
"""
import torch
from torch.nn import functional as F
from .native_data import Episode


def read_batch(vision,tokens,ages,valid):
    """B independent reads over S views/frames, with their actual timestamps."""
    if getattr(vision, 'transdex', False):
        return vision.read_batch(tokens, ages, valid)
    b=tokens.shape[0]
    values=tokens+vision.age(ages[...,None].float())[...,None,:]
    values=values.reshape(b,-1,128)
    padding=~valid[...,None].expand(*valid.shape,48).reshape(b,-1)
    if padding.all(-1).any():raise ValueError('No valid visual observations')
    result,_=vision.attention(vision.queries[None].expand(b,-1,-1),values,values,
        key_padding_mask=padding,need_weights=False)
    return result.flatten(1)


def frame_features(model,patches,depth,ages,valid):
    n=len(patches);v=model.vision
    if getattr(v, 'transdex', False):
        tokens = v(patches, depth)
        return tokens, read_batch(v, tokens, ages, valid)
    rgb=v.rgb(patches.reshape(-1,384,18,32).float())
    dep=v.depth(depth.reshape(-1,2,18,32).float())
    tokens=F.adaptive_avg_pool2d(torch.cat((rgb,dep),1),(6,8)).flatten(-2).transpose(1,2)
    tokens=tokens.reshape(n,3,48,128)+v.position(v.coordinates)[None,None]+v.camera.weight[None,:,None]
    return tokens,read_batch(v,tokens,ages,valid)


def causal_visual_readouts(vision,tokens,times,camera_times,camera_valid,indices,*,batch_size=None):
    """Read the current and two previous real frames at each requested tick.

    Each row is independent. This is the same visual read used by the planner
    and the online rear; optional all-tick reads do not run DP denoising.
    """
    n=len(tokens)
    expected = (n,2,128) if getattr(vision, 'transdex', False) else (n,3,48,128)
    if (tokens.shape!=expected or times.shape!=(n,)
            or camera_times.shape!=(n,3) or camera_valid.shape!=(n,3)
            or camera_valid.dtype!=torch.bool or indices.ndim!=1
            or indices.dtype!=torch.long or not len(indices)
            or (indices<0).any() or (indices>=n).any()):
        raise ValueError('Aligned native visual tokens, times and tick indices required')
    if (not torch.isfinite(times).all() or not torch.isfinite(camera_times).all()
            or (camera_times>times[:,None]+1e-6).any()
            or (times[1:]<=times[:-1]).any()):
        raise ValueError('Finite causal camera and strictly increasing observation times required')
    if batch_size is None:batch_size=len(indices)
    if type(batch_size) is not int or batch_size<1:raise ValueError('Positive visual read batch size required')
    output=[]
    for ticks in indices.split(batch_size):
        frame_indices=ticks[:,None]+torch.arange(-2,1,device=ticks.device)
        selected=frame_indices.clamp_min(0)
        valid=camera_valid[selected]&(frame_indices>=0)[...,None]
        output.append(read_batch(vision,tokens[selected],
            times[ticks,None,None]-camera_times[selected],valid))
    return torch.cat(output)


def encode_dense(model,record,*,episode=None,start=0,stop=None,return_visual=False,selected_anchors=None):
    if model.contract.get('visual_stride')!=1 or model.modality!='G00':
        raise ValueError('Explicit every-tick G00 visual contract required')
    stop=len(record['time']) if stop is None else stop
    if not 0<=start<stop<=len(record['time']):raise ValueError('Invalid full-prefix window')
    if selected_anchors is not None:
        from .anchor_sampling import validate_selected_anchors
        selected_anchors=validate_selected_anchors(selected_anchors,start=start,stop=stop,device=record['time'].device)
    episode=Episode(record['source_root'],record['identity'],model.group) if episode is None else episode
    if episode.visual_stride!=1:raise ValueError('Sparse cache cannot feed continuous model')
    device=next(model.parameters()).device
    robot=record['robot'][:stop].to(device);time=record['time'][:stop].to(device)
    ct=episode.record['camera_time'][:stop].to(device);cv=episode.record['camera_valid'][:stop].to(device)
    if ct.shape!=(stop,3) or not cv.all() or (ct>time[:,None]+1e-6).any():
        raise ValueError('Missing/future native visual frame')
    memory_native=memory_visual=None;tokens=[];native=[];visual=[]
    # Split at TBPTT boundary so the complete real prefix uses current weights,
    # but does not retain gradients. No learned state cache survives an update.
    for lo,hi in [(0,start),(start,stop)]:
        if lo==hi:continue
        with torch.set_grad_enabled(model.training and lo>=start):
            part=[];summaries=[]
            for a in range(lo,hi,32):
                b=min(a+32,hi)
                t,s=frame_features(model,episode.perception['patches'][a:b].to(device),
                    episode.perception['depth'][a:b].to(device),time[a:b,None]-ct[a:b],cv[a:b])
                part.append(t);summaries.append(s)
            part=torch.cat(part);summaries=torch.cat(summaries)
            inputs=model.native_input(model.normalized_robot(robot[lo:hi]))
            for j in range(hi-lo):
                memory_native=model.native_gru(inputs[j:j+1],memory_native)
                memory_visual=model.visual_gru(summaries[j:j+1],memory_visual)
                native.append(memory_native);visual.append(memory_visual)
            tokens.append(part)
    tokens=torch.cat(tokens);native=torch.cat(native);visual=torch.cat(visual)
    if selected_anchors is None:
        anchors=torch.arange(start,stop,device=device);anchors=anchors[anchors%12==0]
    else:anchors=selected_anchors.to(device)
    if not len(anchors):raise ValueError('No planning anchors')
    rindex=anchors[:,None]+torch.arange(-12,1,device=device)
    rvalid=rindex>=0;ri=rindex.clamp_min(0)
    nr=model.normalized_robot(robot)
    rows=torch.cat((nr[ri],(time[anchors,None]-time[ri]).float()[...,None],rvalid.float()[...,None]),-1)
    rows=torch.where(rvalid[...,None],rows,0.).flatten(1)
    readout=causal_visual_readouts(model.vision,tokens,time,ct,cv,anchors)
    condition=model.condition_projection(torch.cat((model.robot_encoder(rows),readout,native[anchors],visual[anchors]),-1))
    if hasattr(model,'frontend_geometry'):
        from .frontend_sensor import fuse
        condition=fuse(model,condition,record['sensor_geometry'].to(device)[anchors])
    if return_visual:
        ticks=torch.arange(start,stop,device=device)
        visual_readout=causal_visual_readouts(model.vision,tokens,time,ct,cv,ticks,batch_size=32)
        return condition,anchors,dict(ticks=ticks,readout=visual_readout)
    return condition,anchors
