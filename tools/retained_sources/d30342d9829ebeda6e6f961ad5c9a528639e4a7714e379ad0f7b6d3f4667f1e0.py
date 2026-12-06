"""CPU sampler/mask replay reconciled with actual successful-step receipts and durable state."""
import argparse,json,time,io,hashlib
from pathlib import Path
import torch
from tools.ab_next_stage import ROOT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json

def audit(role,final=False):
    parent=ROOT/f'shadow_prefix_r04_{role}_u9311_attempt01'
    root=parent/role/'backend'/role
    cfg=read(root/'configuration.json')['residual_pair']
    data=read(root/'state_data/data.json')
    assert not data.get('sampling_strata') and not cfg.get('episode_sampling')
    assert cfg['microbatch']==4 and cfg['tick_window_contract']['target_supervised_ticks']==128
    checkpoint=root/'training'/('last.pt' if final else 'last.pt')
    checkpoint_bytes=checkpoint.read_bytes()
    checkpoint_sha=hashlib.sha256(checkpoint_bytes).hexdigest()
    payload=torch.load(io.BytesIO(checkpoint_bytes),map_location='cpu',weights_only=False)
    ids=data['splits']['train'];masks={};eligible={};executed={};suggested={};index=read(root/'nominal/index.json')
    import numpy as np
    from visuotactile.local_feedback_adapter import measured_gate
    geometry={r['identity']:r for r in read(Path(cfg['sensor_geometry']['cache_root'])/'complete.json')['episodes']}
    minimum_boundary_margin=1.

    for identity in ids:
        path=root/'nominal'/(identity+'.pt')
        assert sha256(path)==index['episodes'][identity]['sha256']
        record=torch.load(path,map_location='cpu',weights_only=False)
        executed[identity]=record['supervision_mask'].bool().cpu().clone()
        manifest=read(cfg['recorded_shadow_supervision']['manifest']);assert sha256(cfg['recorded_shadow_supervision']['manifest'])==cfg['recorded_shadow_supervision']['manifest_sha256']
        suggested[identity]=torch.zeros_like(executed[identity])
        if identity in manifest['episodes']:
            label=manifest['episodes'][identity];assert sha256(label['payload'])==label['payload_sha256']
            with np.load(label['payload']) as z:
                suggested[identity]=torch.from_numpy(z['additional_mask'].copy());assert torch.equal(executed[identity],torch.from_numpy(z['executed_mask'].copy()))
        assert not (executed[identity]&suggested[identity]).any()
        masks[identity]=executed[identity]|suggested[identity]
        entry=geometry[identity];assert sha256(entry['cache'])==entry['cache_sha256']
        with np.load(entry['cache']) as raw:condition=torch.from_numpy(raw['condition'].copy())
        eligible[identity]=(measured_gate(condition,cfg['local_feedback_adapter'])>0)&masks[identity]
        distance=condition[:,38:50].reshape(-1,4,3).mean(1).norm(dim=-1)
        minimum_boundary_margin=min(minimum_boundary_margin,float((distance-.08).abs().min()))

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
    actual_new={x['identity'] for x in read(ROOT/'correction_round04_attempt01/learning_data_attempt02/registration.json')['admission_receipts']}
    new=[i for i in ids if i in actual_new]
    reports=[dict(identity=i,supervised_ticks=int(masks[i].sum()),executed_ticks=int(executed[i].sum()),unexecuted_suggestion_ticks=int(suggested[i].sum()),visits=visits[i],minimum_distinct_updates=int(counts[i][masks[i]].min()),maximum_distinct_updates=int(counts[i][masks[i]].max())) for i in new]
    if final:
        assert read(parent/'project_exit.json')['children_reaped']
        reg=read(parent/'registration.json')
        assert payload['epoch']==59 and payload['next_episode_group']==32
        assert read(root/'training/finished.json')['updates']==payload['updates']
        assert all(58<=v<=59 for v in visits.values()) and all_counts.min()==58 and all_counts.max()==59
        assert payload['updates']==9311 and payload['configuration']['frozen_local_history_reuse']['version']=='frozen_local_recurrent_state_reuse_v1'
        assert len(torch.cat([counts[i][eligible[i]] for i in ids]))==17126
        assert payload['configuration']['sensor_geometry']['estimator_extension']==read(ROOT/'sensor_geometry_reinitialize_r04_v1/registration.json')['estimator_extension']
    reg=read(parent/'registration.json')
    original=torch.load(reg['parent_backend'],map_location='cpu',weights_only=False)
    assert sha256(reg['parent_backend'])==reg['parent_backend_sha256']
    assert sha256(reg['frontend'])==reg['frontend_sha256']==payload['configuration']['base_sha256']
    assert all(torch.equal(value,payload['model'][key]) for key,value in original['model'].items())
    from visuotactile.models.native_dp import load_residual
    deployed=load_residual(payload,'cpu')
    trained_indices={i for i,(name,p) in enumerate(deployed.named_parameters()) if name.startswith('local_feedback_adapter.')}
    assert set(payload['optimizer']['state'])==trained_indices and len(trained_indices)==6
    assert not torch.count_nonzero(deployed.sensor_geometry.net[-1].weight) and not torch.count_nonzero(deployed.sensor_geometry.net[-1].bias)
    eligible_counts=torch.cat([counts[i][eligible[i]] for i in ids])
    assert len(eligible_counts)>0 and minimum_boundary_margin>1e-7
    eligible_rows=[dict(identity=i,supervised_ticks=int(masks[i].sum()),executed_ticks=int(executed[i].sum()),unexecuted_suggestion_ticks=int(suggested[i].sum()),eligible_ticks=int(eligible[i].sum()),
      minimum_distinct_updates=int(counts[i][eligible[i]].min()) if eligible[i].any() else None,
      maximum_distinct_updates=int(counts[i][eligible[i]].max()) if eligible[i].any() else None) for i in ids]

    assert not torch.cuda.is_initialized()
    populations=[]
    for label,maskset in [('executed',executed),('suggested_unexecuted',suggested)]:
        c=torch.cat([counts[i][maskset[i]] for i in ids]);populations.append(dict(kind=label,population=len(c),minimum_distinct_updates=int(c.min()),maximum_distinct_updates=int(c.max()),total_tick_updates=int(c.sum())))
    assert populations[0]['population']==22422 and populations[1]['population']==1360
    result=dict(role=role,final=final,utc=time.time(),checkpoint=str(checkpoint),checkpoint_sha256=checkpoint_sha,
        updates=updates,epoch=payload['epoch'],next_episode_group=payload['next_episode_group'],
        supervised_ticks=supervised,control_ticks=history,total_supervised_tick_population=len(all_counts),legal_tick_population=22422,unexecuted_suggestion_population=1360,supervision_populations=populations,
        minimum_distinct_updates=int(all_counts.min()),maximum_distinct_updates=int(all_counts.max()),
        new_corrections=reports,sampler_rng_exact=True,all_update_receipts_reconciled=True,
        gradient_eligible_population=len(eligible_counts),gradient_eligible_minimum_updates=int(eligible_counts.min()),
        gradient_eligible_maximum_updates=int(eligible_counts.max()),eligible_rows=eligible_rows,
        minimum_distance_boundary_margin_m=minimum_boundary_margin,eligibility_not_proof_of_nonzero_per_label_gradient=True,
        zero_gradient_optimizer_updates=sum(float(r['gradient_norm'])==0 for r in rows),
        positive_gradient_optimizer_updates=sum(float(r['gradient_norm'])>0 for r in rows),
        inherited_full_state_exact=True,optimizer_state_only_six_adapter_parameters=True,
        frontend_sha256=reg['frontend_sha256'],parent_backend_sha256=reg['parent_backend_sha256'],
        scope='Deterministic CPU replay of every shuffled deck, original executed mask plus separately hashed unexecuted teacher-suggestion overlay and successful128-tick update; matches actual update aggregates and durable RNG/order/counts. Per-tick indices reconstructed, not recorded at runtime.')
    atomic_json(ROOT/f'shadow_prefix_r04_{role}_{"final" if final else "live"}_audit.json',result)
    print(json.dumps(result))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('role',choices=['A','B']);p.add_argument('--final',action='store_true');a=p.parse_args();audit(a.role,a.final)
