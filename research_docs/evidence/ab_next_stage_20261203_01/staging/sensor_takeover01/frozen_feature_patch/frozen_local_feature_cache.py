"""Staged, opt-in training cache; deployment always replays the real controller.

The parent and every input transform must be frozen. Each source is replayed
causally from tick zero. Only the MLP sees gradients; its parameters and outputs
are never cached. Batch arithmetic differences require an actual CUDA gate.
"""
import copy
import time
import torch

PROFILE=dict(version='frozen_center_local_input_cache_v1',scope='training_only',
    cached='current197input,parent_raw29,measured_gate',
    source='complete per-source actual causal history from zero at fixed inherited weights',
    trainable='center local MLP only',dtype='float32',
    arithmetic='per-source replay can differ from grouped replay by FP32 rounding; CUDA and update comparisons required',
    deployment_changed=False)

def validate(model,request):
    from visuotactile.local_feedback_adapter import CENTER_PROFILE
    if request!=PROFILE:
        raise ValueError('Unknown frozen local feature cache profile')
    if getattr(model,'local_feedback_adapter_profile',None)!=CENTER_PROFILE:
        raise ValueError('Cache is restricted to the current-only center MLP')
    if any(p.requires_grad!=name.startswith('local_feedback_adapter.') for name,p in model.named_parameters()):
        raise ValueError('Every inherited parameter and input transform must be frozen')
    if torch.count_nonzero(model.sensor_geometry.net[-1].weight) or torch.count_nonzero(model.sensor_geometry.net[-1].bias):
        raise ValueError('Inherited geometry embedding must remain zero and frozen')
    if any(isinstance(m,torch.nn.Dropout) and m.p for m in model.modules()):
        raise ValueError('Stochastic frozen features cannot be cached')

@torch.no_grad()
def build(model,records,lease,request=PROFILE,progress=None):
    from visuotactile.native_data import residual_batch
    from visuotactile.local_feedback_adapter import CENTER_PROFILE,measured_gate
    validate(model,request)
    device=next(model.parameters()).device;started=time.perf_counter();output={};rows=[]
    prior_training=model.training;model.eval()
    try:
        for identity,record in records.items():
            capture={}
            def capture_features(module,args):capture['features']=args[0].detach().clone()
            def capture_parent(module,args,value):capture['parent_raw']=value.detach().clone()
            handles=[model.local_feedback_adapter.net.register_forward_pre_hook(capture_features),
                     model.policy.register_forward_hook(capture_parent)]
            try:
                with lease.block():
                    inputs=residual_batch([record],0,len(record['robot']),device)
                    raw,_=model(inputs)
                    gate=measured_gate(inputs['sensor_geometry'],CENTER_PROFILE)
                    reconstructed=torch.where(inputs['valid'][...,None],capture['parent_raw']+model.local_feedback_adapter.net(capture['features'])*gate[...,None],0.)
                    if not torch.equal(raw,reconstructed):
                        raise ValueError('Recorded local input does not reconstruct the full output')
                    if capture['features'].shape!=(1,len(record['robot']),197):
                        raise ValueError('Frozen input does not match every actual observation')
                    output[identity]={key:value[0].cpu().contiguous() for key,value in capture.items()}
                    output[identity]['gate']=gate[0].cpu().contiguous()
            finally:
                for handle in handles:handle.remove()
            for value in output[identity].values():
                if value.dtype!=torch.float32 or not torch.isfinite(value).all() or value.requires_grad:
                    raise ValueError('Cache requires finite detached float32 features')
            rows.append(dict(identity=identity,frames=len(record['robot']),
                bytes=sum(v.numel()*v.element_size() for v in output[identity].values())))
            if progress:progress(dict(completed=len(rows),total=len(records),wall_s=time.perf_counter()-started))
    finally:
        model.train(prior_training)
    return output,dict(profile=copy.deepcopy(request),episodes=rows,
        wall_s=time.perf_counter()-started,bytes=sum(row['bytes'] for row in rows),
        local_trainable_parameters_cached=False,formal_updates=0)

def forward(model,cache,identities,start,stop,valid):
    """Recompute the current MLP on immutable inputs; only native valid ticks act."""
    if stop<=start or valid.shape!=(len(identities),stop-start):
        raise ValueError('Invalid local feature window')
    def batch(key):
        sample=cache[identities[0]][key]
        value=sample.new_zeros(len(identities),stop-start,*sample.shape[1:])
        for lane,identity in enumerate(identities):
            row=cache[identity][key][start:stop]
            value[lane,:len(row)]=row
            if int(valid[lane].sum())!=len(row):
                raise ValueError('Source feature length and actual observation validity differ')
        return value.to(device=valid.device)
    correction=model.local_feedback_adapter.net(batch('features'))*batch('gate')[...,None]
    return torch.where(valid[...,None],batch('parent_raw')+correction,0.)
