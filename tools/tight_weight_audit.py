"""Actual source/slot coefficients before clipping/Adam; no learning or new data."""
import json,math
import torch
from visuotactile.dual_data import Pool
from visuotactile.dual_temporal import action_windows,overlap_weights


def audit():
    p=Pool();ids=p.ids('train');total=sum(int(p.records[i]['supervision_mask'].sum()) for i in ids);steps=math.ceil(len(ids)/2)
    old=[];new=[];overlap=[];sources={};base=[];masks=[]
    for i in ids:
        tr=p.trajectory(i);d=tr.data;a,w,count=overlap_weights(d,12);_,vm,ix=action_windows(d,a,12)
        mass=torch.zeros(len(tr),dtype=torch.float64);mass.scatter_add_(0,ix[vm],w[vm].double())
        assert torch.allclose(mass[d['supervision_mask']],torch.ones(len(a),dtype=torch.float64),atol=2e-7)
        old.extend([1/(len(ids)*len(a))]*len(a));new.extend((mass[d['supervision_mask']]/total).tolist())
        overlap.extend(count[d['supervision_mask']].tolist())
        _,v,ix=action_windows(d,a,16,offset=-1);nxt=ix+1;fv=d['force_valid'][nxt.clamp(0,len(tr)-1)]&v[...,None]&(nxt<len(tr))[...,None]&(nxt>=0)[...,None]
        m=torch.cat((v[...,None].expand(-1,-1,29),fv),-1)
        sources[i]=(ix,m,len(tr));base.extend((i,j) for j in range(len(a)));masks.extend(m.sum((1,2)).tolist())
    torch.manual_seed(42);deck=torch.randperm(len(base)).tolist();weights={i:torch.zeros(n,44,dtype=torch.float64) for i,(_,_,n) in sources.items()}
    for start in range(0,len(deck),64):
        selected=deck[start:start+64];den=sum(masks[k] for k in selected)
        for k in selected:
            i,j=base[k];ix,m,n=sources[i];v=m[j]
            for slot in range(16):
                if v[slot].any():weights[i][int(ix[j,slot])]+=v[slot]/den
    def summary(a):
        t=torch.as_tensor(a,dtype=torch.float64);return dict(min=float(t.min()),max=float(t.max()),mean=float(t.mean()),ratio=float(t.max()/t.min()))
    fp=torch.cat([w[w[:,:29].sum(-1)>0] for w in weights.values()]);force=fp[:,29:];force=force[force>0]
    return dict(histories=len(ids),effective_source_actions=total,b_steps_per_epoch=steps,
        b_old_epoch_objective_source_coefficient=summary(old),b_new_epoch_objective_source_coefficient=summary(new),
        b_update_coefficient=steps/total,b_formula='L_batch=(ceil(N_histories/2)/N_actions)*sum_windows,sum_slots mask/count_s*(0.5 mean_arm e2+0.5 mean_hand e2); mean of ALL epoch batches = global action mean; tail uses SAME denominator',
        b_overlap_count=summary(overlap),fp_first_shuffle_action_channel_sum_update_coefficient=summary(fp[:,:29].flatten()),
        fp_first_shuffle_force_channel_sum_update_coefficient=summary(force),
        fp_principle='author valid-channel masked v-MSE; no inverse overlap correction; whole effective batch denominator; actual training shuffle depends on model initialization RNG',
        limitation='coefficients before gradient clipping/Adam; nonlinear updates and changing parameters cannot be represented as a single fixed weighted regression')

if __name__=='__main__':print(json.dumps(audit(),indent=2))
