"""CPU sampler/mask replay reconciled with actual successful-step receipts and durable state."""
import argparse,json,time,io,hashlib
from pathlib import Path
import torch
from tools.ab_next_stage import ROOT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json

def audit(role,final=False):
    parent=ROOT/f'frontend_adapt12501_local_{role}_e60_attempt01'
    root=parent/role/'backend'/role
    cfg=read(root/'configuration.json')['residual_pair']
    data=read(root/'state_data/data.json')
    assert not data.get('sampling_strata') and not cfg.get('episode_sampling')
    assert cfg['microbatch']==4 and cfg['tick_window_contract']['target_supervised_ticks']==128
    checkpoint=root/'training'/('comparison_epoch_60.pt' if final else 'last.pt')
    checkpoint_bytes=checkpoint.read_bytes()
    checkpoint_sha=hashlib.sha256(checkpoint_bytes).hexdigest()
    payload=torch.load(io.BytesIO(checkpoint_bytes),map_location='cpu',weights_only=False)
    ids=data['splits']['train'];masks={};eligible={};index=read(root/'nominal/index.json')
    from visuotactile.frozen_local_feature_cache import PROFILE as CACHE_PROFILE
    cache_receipt=read(root/'frozen_local_feature_receipt.json')
    assert cfg['frozen_local_feature_cache']==payload['configuration']['frozen_local_feature_cache']==cache_receipt['profile']==CACHE_PROFILE
    assert not cache_receipt['deployment_uses_cache'] and not cache_receipt['persistent_cache_reused']
    assert not cache_receipt['local_trainable_parameters_cached'] and cache_receipt['formal_updates']==0
    assert cache_receipt['data_sha256']==sha256(root/'state_data/data.json')
    assert cache_receipt['nominal_index_sha256']==sha256(root/'nominal/index.json')
    assert cache_receipt['initialized_configuration_sha256']==sha256(root/'training/configuration.json')
    cache_rows=cache_receipt['episodes']
    assert [r['identity'] for r in cache_rows]==ids
    assert not set(ids)&set(data['splits']['validation'])
    import numpy as np
    from visuotactile.local_feedback_adapter import measured_gate
    geometry={r['identity']:r for r in read(Path(cfg['sensor_geometry']['cache_root'])/'complete.json')['episodes']}
    minimum_boundary_margin=1.

    for identity in ids:
        path=root/'nominal'/(identity+'.pt')
        assert sha256(path)==index['episodes'][identity]['sha256']
        record=torch.load(path,map_location='cpu',weights_only=False)
        masks[identity]=record['supervision_mask'].bool().cpu().clone()
        cached=cache_rows[ids.index(identity)]
        assert cached['frames']==len(record['robot'])
        assert cached['bytes']==cached['frames']*(197+29+1)*4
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
    actual_new=set(data['aggregation']['new_training_ids'])
    new=[i for i in ids if i in actual_new]
    reports=[dict(identity=i,legal_ticks=int(masks[i].sum()),visits=visits[i],minimum_distinct_updates=int(counts[i][masks[i]].min()),maximum_distinct_updates=int(counts[i][masks[i]].max())) for i in new]
    if final:
        assert read(parent/'project_exit.json')['children_reaped']
        reg=read(parent/'registration.json');reg['frontend_sha256']=read(parent/role/'training/deployment_selection.json')['sha256']
        assert payload['epoch']==60 and payload['next_episode_group']==len(ids)
        assert read(root/'training/finished.json')['updates']==payload['updates']
        assert all(v==60 for v in visits.values()) and all_counts.min()==all_counts.max()==60
        assert payload['updates']==reg['predicted_updates'] and payload['configuration']['frozen_local_history_reuse']['version']=='frozen_local_recurrent_state_reuse_v1'
        assert len(torch.cat([counts[i][eligible[i]] for i in ids]))==reg['expected_gradient_eligible_population']
        assert payload['configuration']['sensor_geometry']['estimator_extension']==read(ROOT/'sensor_geometry_sensor_takeover01_v1/registration.json')['estimator_extension']
    reg=read(parent/'registration.json');reg['frontend_sha256']=read(parent/role/'training/deployment_selection.json')['sha256']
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
    eligible_rows=[dict(identity=i,legal_ticks=int(masks[i].sum()),eligible_ticks=int(eligible[i].sum()),
      minimum_distinct_updates=int(counts[i][eligible[i]].min()) if eligible[i].any() else None,
      maximum_distinct_updates=int(counts[i][eligible[i]].max()) if eligible[i].any() else None) for i in ids]

    assert not torch.cuda.is_initialized()
    assert cache_receipt['bytes']==sum(r['bytes'] for r in cache_rows)
    result=dict(role=role,final=final,utc=time.time(),checkpoint=str(checkpoint),checkpoint_sha256=checkpoint_sha,
        updates=updates,epoch=payload['epoch'],next_episode_group=payload['next_episode_group'],
        supervised_ticks=supervised,control_ticks=history,legal_tick_population=len(all_counts),
        minimum_distinct_updates=int(all_counts.min()),maximum_distinct_updates=int(all_counts.max()),
        new_corrections=reports,sampler_rng_exact=True,all_update_receipts_reconciled=True,
        gradient_eligible_population=len(eligible_counts),gradient_eligible_minimum_updates=int(eligible_counts.min()),
        gradient_eligible_maximum_updates=int(eligible_counts.max()),eligible_rows=eligible_rows,
        minimum_distance_boundary_margin_m=minimum_boundary_margin,eligibility_not_proof_of_nonzero_per_label_gradient=True,
        zero_gradient_optimizer_updates=sum(float(r['gradient_norm'])==0 for r in rows),
        positive_gradient_optimizer_updates=sum(float(r['gradient_norm'])>0 for r in rows),
        inherited_full_state_exact=True,optimizer_state_only_six_adapter_parameters=True,
        frontend_sha256=reg['frontend_sha256'],parent_backend_sha256=reg['parent_backend_sha256'],
        frozen_feature_receipt_sha256=sha256(root/'frozen_local_feature_receipt.json'),
        frozen_feature_build_s=cache_receipt['wall_s'],frozen_feature_bytes=cache_receipt['bytes'],
        cache_train_sources=len(cache_rows),cache_frames=sum(r['frames'] for r in cache_rows),
        cache_validation_sources=0,deployment_uses_cache=False,
        scope='Deterministic CPU replay of every shuffled deck, native supervision mask and successful 128-tick update; matches actual update aggregates and durable RNG/order/counts. Per-tick indices reconstructed, not recorded at runtime.')
    atomic_json(ROOT/f'frontend_adapt12501_local_{role}_{"final" if final else "live"}_audit.json',result)
    print(json.dumps(result))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('role',choices=['A','B']);p.add_argument('--final',action='store_true');a=p.parse_args();audit(a.role,a.final)
