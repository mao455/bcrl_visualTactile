"""CPU sampler/mask replay reconciled with actual successful-step receipts and durable state."""
import argparse,json,time,io,hashlib
from pathlib import Path
import torch
from tools.ab_next_stage import ROOT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json

def audit(role,variant,final=False):
    parent=ROOT/f'r03_frozen_{variant}_{role}_attempt01'
    root=parent/role/'backend'/role
    cfg=read(root/'configuration.json')['residual_pair']
    data=read(root/'state_data/data.json')
    assert not data.get('sampling_strata') and not cfg.get('episode_sampling')
    assert cfg['microbatch']==4 and cfg['tick_window_contract']['target_supervised_ticks']==128
    checkpoint=root/'training'/'last.pt'
    checkpoint_bytes=checkpoint.read_bytes()
    checkpoint_sha=hashlib.sha256(checkpoint_bytes).hexdigest()
    payload=torch.load(io.BytesIO(checkpoint_bytes),map_location='cpu',weights_only=False)
    ids=data['splits']['train'];masks={};index=read(root/'nominal/index.json')
    for identity in ids:
        path=root/'nominal'/(identity+'.pt')
        assert sha256(path)==index['episodes'][identity]['sha256']
        record=torch.load(path,map_location='cpu',weights_only=False)
        masks[identity]=record['supervision_mask'].bool().cpu().clone()
    counts={i:torch.zeros(len(m),dtype=torch.int64) for i,m in masks.items()}
    visits={i:0 for i in ids};generator=torch.Generator().manual_seed(cfg['initialization_seed'])
    rows=[json.loads(x) for x in (root/'training/loss.jsonl').read_text().splitlines()][:payload['updates']]
    updates=0;supervised=0;history=0
    for epoch in range(1,payload['epoch']+1):
        order=[ids[i] for i in torch.randperm(len(ids),generator=generator).tolist()]
        endgroup=payload['next_episode_group'] if epoch==payload['epoch'] else len(order)
        for offset in range(0,endgroup,4):
            selected=order[offset:offset+4];length=max(len(masks[i]) for i in selected)
            pending={};mass=0;chunks=0;observed=0
            for start in range(0,length,32):
                stop=min(start+32,length)
                current={i:(masks[i][start:stop].nonzero().flatten()+start).tolist() for i in selected}
                n=sum(len(t) for t in current.values())
                tick_n=sum(max(0,min(stop,len(masks[i]))-start) for i in selected)
                history+=tick_n
                if n:
                    mass+=n;chunks+=1;observed+=tick_n
                    for i,ticks in current.items():pending.setdefault(i,set()).update(ticks)
                if mass and (mass>=128 or stop==length):
                    row=rows[updates];updates+=1;supervised+=mass
                    assert (row['update'],row['epoch'],row['supervised_ticks'],row['window_chunks'],row['history_ticks'])==(updates,epoch,mass,chunks,observed)
                    assert row['loss_weight_mass']==mass and row['fixed_denominator']==128
                    for i,ticks in pending.items():
                        if ticks:counts[i][torch.tensor(sorted(ticks))]+=1
                    pending={};mass=0;chunks=0;observed=0
            assert not mass
            for i in selected:visits[i]+=1
    assert updates==len(rows)==payload['updates']
    assert supervised==payload['supervised_ticks'] and history==payload['control_ticks']
    assert visits==payload['episode_counts'] and order==payload['episode_order']
    assert torch.equal(generator.get_state(),payload['schedule_rng'])
    all_counts=torch.cat([counts[i][m] for i,m in masks.items()])
    actual_new={x['identity'] for x in read(ROOT/'correction_round03_attempt01/learning_data_attempt01/registration.json')['admission_receipts']}
    new=[i for i in ids if i in actual_new]
    reports=[dict(identity=i,legal_ticks=int(masks[i].sum()),visits=visits[i],minimum_distinct_updates=int(counts[i][masks[i]].min()),maximum_distinct_updates=int(counts[i][masks[i]].max())) for i in new]
    if final:
        assert read(parent/'project_exit.json')['children_reaped']
        reg=read(parent/'registration.json')
        assert payload['updates']==reg['matched_update_stop']['updates']
        assert dict(epoch=payload['epoch'],next_group=payload['next_episode_group'])==reg['matched_update_stop']['boundary']
        assert read(root/'training/finished.json')['matched_update_complete']
    assert not torch.cuda.is_initialized()
    result=dict(role=role,variant=variant,final=final,utc=time.time(),checkpoint=str(checkpoint),checkpoint_sha256=checkpoint_sha,
        updates=updates,epoch=payload['epoch'],next_episode_group=payload['next_episode_group'],
        supervised_ticks=supervised,control_ticks=history,legal_tick_population=len(all_counts),
        minimum_distinct_updates=int(all_counts.min()),maximum_distinct_updates=int(all_counts.max()),
        new_corrections=reports,sampler_rng_exact=True,all_update_receipts_reconciled=True,
        scope='Deterministic CPU replay of every shuffled deck, native supervision mask and successful 128-tick update; matches actual update aggregates and durable RNG/order/counts. Per-tick indices reconstructed, not recorded at runtime.')
    atomic_json(ROOT/f'r03_frozen_{variant}_{role}_{"final" if final else "live"}_audit.json',result)
    print(json.dumps(result))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('role',choices=['A','B']);p.add_argument('variant',choices=['old','new']);p.add_argument('--final',action='store_true');a=p.parse_args();audit(a.role,a.variant,a.final)
