"""Actual source/slot coefficients before clipping/Adam; no learning or new data."""
import json,math,gc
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
    from visuotactile.dual_training import load_config,make_model
    torch.manual_seed(2026111401);model=make_model(load_config('configs/visual_history_b.json'));del model;gc.collect()
    bdeck=torch.randperm(len(ids)).tolist();realized_old=[]
    for start in range(0,len(ids),2):
        selected=bdeck[start:start+2]
        for index in selected:
            n=int(p.records[ids[index]]['supervision_mask'].sum());realized_old.extend([1/(steps*len(selected)*n)]*n)
    torch.manual_seed(42);model=make_model(load_config('configs/implicitrdp_fp.json'));del model;gc.collect()
    deck=torch.randperm(len(base)).tolist();weights={i:torch.zeros(n,44,dtype=torch.float64) for i,(_,_,n) in sources.items()}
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
        b_old_expected_epoch_objective_source_coefficient=summary(old),b_old_realized_first_epoch_source_coefficient=summary(realized_old),b_old_tail_history=ids[bdeck[-1]],b_new_epoch_objective_source_coefficient=summary(new),
        b_update_coefficient=steps/total,b_formula='L_batch=(ceil(N_histories/2)/N_actions)*sum_windows,sum_slots mask/count_s*(0.5 mean_arm e2+0.5 mean_hand e2); mean of ALL epoch batches = global action mean; tail uses SAME denominator',
        b_overlap_count=summary(overlap),fp_first_shuffle_action_channel_sum_update_coefficient=summary(fp[:,:29].flatten()),
        fp_first_shuffle_force_channel_sum_update_coefficient=summary(force),
        fp_principle='author valid-channel masked v-MSE; no inverse overlap correction; whole effective batch denominator; first epoch shuffle includes exact model initialization RNG consumption',
        limitation='coefficients before gradient clipping/Adam; nonlinear updates and changing parameters cannot be represented as a single fixed weighted regression')

def actual_b_checkpoint(filename):
    s=torch.load(filename,map_location='cpu',weights_only=False,mmap=True)
    c=s['identity']['config']
    if c['method']!='visual_history_b' or s['identity']['stage']!='frontend':
        raise ValueError('Expected a B frontend recovery checkpoint with exposure')
    p=Pool(c['manifest']);ids=p.ids('train');total=sum(int(p.records[i]['supervision_mask'].sum()) for i in ids)
    expected=math.ceil(len(ids)/c['effective_batch'])/total
    values=[];visits=[];invalid=[]
    for i in ids:
        m=p.records[i]['supervision_mask'];e=s['exposure'][i];v=e['first_slot'][m];a=e['action_coefficient'][m]
        values.append(a[v>0]/v[v>0]);visits.append(v);invalid.append(e['action_coefficient'][~m])
        if not torch.equal(e['optimizer_updates'][m],v):raise ValueError('Source optimization exposure differs from complete-history visits')
    a=torch.cat(values);v=torch.cat(visits);bad=torch.cat(invalid)
    if not len(a):raise ValueError('No actual optimizer exposure')
    error=float((a-expected).abs().max())
    if error>2e-10 or (bad.numel() and bad.abs().max()!=0):raise ValueError('Actual source coefficient mismatch')
    return dict(epoch=s['epoch'],updates=s['updates'],position=s['position'],source_actions=total,
                minimum_visits=int(v.min()),maximum_visits=int(v.max()),
                per_visit_coefficient_min=float(a.min()),per_visit_coefficient_max=float(a.max()),
                expected_per_visit_coefficient=expected,maximum_error=error,invalid_source_coefficient=0,
                scope='actual accumulated pre-clipping/Adam source coefficients; not inferred from history lengths')


def actual_fp_checkpoint(filename):
    s=torch.load(filename,map_location='cpu',weights_only=False,mmap=True)
    c=s['identity']['config']
    if c['method']!='implicitrdp_fp' or s['identity']['stage']!='frontend':raise ValueError('Expected an FP recovery checkpoint')
    pool=Pool(c['manifest']);actions=[];forces=[];visits=[]
    for identity in pool.ids('train'):
        d=pool.trajectory(identity).data;e=s['exposure'][identity];m=d['supervision_mask']
        action=e['action_coefficient'];force=e['force_coefficient']
        next_force=torch.cat((d['force_valid'][1:],torch.zeros_like(d['force_valid'][:1])))&m[:,None]
        if action[~m].abs().sum() or force[~next_force].abs().sum():raise ValueError('Invalid source action or missing future force has optimizer weight')
        if not torch.isfinite(action).all() or not torch.isfinite(force).all():raise ValueError('Nonfinite source coefficient')
        actions.append(action[m]);forces.append(force[next_force]);visits.append(e['first_slot'][m])
    def summarize(values):
        v=torch.cat(values);positive=v[v>0]
        return dict(channels=len(v),positive_channels=len(positive),minimum=float(positive.min()) if len(positive) else None,
                    maximum=float(positive.max()) if len(positive) else None,mean=float(v.mean()),
                    maximum_to_minimum=float(positive.max()/positive.min()) if len(positive) else None)
    v=torch.cat(visits)
    return dict(epoch=s['epoch'],updates=s['updates'],position=s['position'],source_actions=len(v),
                minimum_first_slot_visits=int(v.min()),maximum_first_slot_visits=int(v.max()),
                action_channel_sum_update_coefficient=summarize(actions),future_force_channel_sum_update_coefficient=summarize(forces),
                invalid_source_and_missing_force_coefficient=0,
                scope='actual cumulative per-channel masked v-MSE coefficients before Adam; author FP overlap retained; force coefficient indexed by action t for F[t+1]')


def actual_checkpoint(filename):
    s=torch.load(filename,map_location='cpu',weights_only=False,mmap=True)
    method=s['identity']['config']['method'];del s
    return (actual_b_checkpoint if method=='visual_history_b' else actual_fp_checkpoint)(filename)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--checkpoint')
    args=parser.parse_args()
    print(json.dumps(actual_checkpoint(args.checkpoint) if args.checkpoint else audit(),indent=2))
