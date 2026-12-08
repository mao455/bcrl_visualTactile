"""Teacher-forced scoring on the real deployment clock, including masked prefixes.

Full-H scores require a legal refresh and remain in its contiguous expert segment.
Execution scores cover every legal source action on the unchanged K cursor, even
when the plan was refreshed in a student prefix. Neither mask is a model input.
"""
import torch
from .dual_temporal import action_windows
from .dual_methods import VISUAL_METHODS,STATE_METHODS,require_known


def horizon_labels(record, refresh, horizon, offset=0):
    index=refresh+offset+torch.arange(horizon)
    if bool(record['supervision_mask'][refresh]):
        truth,valid,index=action_windows(record,[refresh],horizon,offset=offset)
        return truth[0],valid[0],index[0]
    return record['u'][index.clamp(0,len(record['u'])-1)],torch.zeros(horizon,dtype=torch.bool),index


def score_prediction(metrics, record, prediction, refresh, current, *, offset, full_h):
    truth,valid,index=horizon_labels(record,refresh,len(prediction),offset)
    if full_h:
        valid &= index>=current
        metrics['full_h_error2']+=float(((prediction-truth).square()*valid[:,None]).sum())
        metrics['full_h_channels']+=int(valid.sum())*29
    slot=current-refresh-offset
    if not 0<=slot<len(prediction):raise ValueError('Deployment cursor outside predicted horizon')
    if bool(record['supervision_mask'][current]):
        metrics['execution_error2']+=float((prediction[slot]-record['u'][current]).square().sum())
        metrics['execution_channels']+=29


@torch.no_grad()
def evaluate(c, *, checkpoint=None, device='cuda', limit=None):
    from .dual_data import Pool,path
    from .dual_training import load_frontend,move
    require_known(c['method'])
    pool=Pool(c['manifest']);model,_=load_frontend(c,checkpoint,device)
    metrics=dict(full_h_error2=0.,full_h_channels=0,execution_error2=0.,execution_channels=0,
                 full_h_legal_refreshes=0,full_h_masked_refreshes=0)
    reached_metrics=dict(metrics) if c['method']=='visual_history_a2' else None
    for identity in pool.ids('validation')[:1 if c.get('smoke_ticks') else None]:
        tr=pool.trajectory(identity);d=dict(tr.data);
        if c['method'] in STATE_METHODS:d['u']=d['q_reached']
        n=min(len(tr),limit or c.get('smoke_ticks',len(tr)))
        generator=torch.Generator(device=device).manual_seed(c['seed'])
        commit=3 if c['method'] in VISUAL_METHODS else 6
        if c['method'] in VISUAL_METHODS:
            from .visual_history_b.features import load_or_build
            features=move(load_or_build(tr,path(c.get('feature_directory',str(path(c['output'])/'features'))),device,limit=n),device)
            condition,_,_=model.encode(move(d,device),features,stop=n)
        for refresh in range(0,n,commit):
            key='full_h_legal_refreshes' if bool(d['supervision_mask'][refresh]) else 'full_h_masked_refreshes'
            metrics[key]+=1
            if c['method'] in VISUAL_METHODS:
                prediction=model.predict(condition[refresh:refresh+1],torch.randn(1,12,model.output_dim,device=device,generator=generator)).cpu()[0]
                if reached_metrics is not None:
                    for j in range(min(commit,n-refresh)):
                        score_prediction(reached_metrics,dict(d,u=d['q_reached']),prediction[...,29:],refresh,refresh+j,offset=0,full_h=j==0)
                    prediction=prediction[...,:29]
                for j in range(min(commit,n-refresh)):
                    score_prediction(metrics,d,prediction,refresh,refresh+j,offset=0,full_h=j==0)
            else:
                from .implicitrdp_fp.data import sample,collate
                noise=torch.randn(1,16,44,device=device,generator=generator);slow=None
                for j in range(min(commit,n-refresh)):
                    # Labels and supervision masks must never enter the network.
                    batch=collate([sample(tr,refresh,known_until=refresh+j,supervise=False)],device)
                    if slow is None:slow=model.slow(model.normalize_inputs(batch))
                    prediction=model.predict(batch,noise,slow).cpu()[0,:,:29]+d['q'][refresh]
                    score_prediction(metrics,d,prediction,refresh,refresh+j,offset=-1,full_h=True)
    result = {**metrics,**{name+'_mse_rad2':metrics[name+'_error2']/max(1,metrics[name+'_channels']) for name in ('full_h','execution')},
            'scope':'teacher-forced held-out replay; full H only at legal refreshes within their expert segment; execution every legal current source action; FP current/future slots rescored with latest causal force; no success-rate claim'}

    result['physical_label']='reached_state_z' if c['method'] in STATE_METHODS else 'executed_command_y'
    if reached_metrics is not None:
        result['reached_state_z']={**reached_metrics,**{name+'_mse_rad2':reached_metrics[name+'_error2']/max(1,reached_metrics[name+'_channels']) for name in ('full_h','execution')}}
    return result
