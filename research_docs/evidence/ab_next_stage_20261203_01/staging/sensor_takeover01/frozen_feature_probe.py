"""CPU-only discarded-update test for caching a fully frozen parent's local inputs.

Standalone per-source replay is deliberately compared with four-lane chunked
training, so any batch/sequence arithmetic differences are measured explicitly.
This does not install an optimization or contribute formal optimizer updates.
"""
import copy, json, time
from pathlib import Path
import torch
from tools.ab_next_stage import ROOT, read
from visuotactile.compact import sha256
from visuotactile.models.native_dp import load_residual
from visuotactile.native_data import residual_batch
from visuotactile.sensor_feedback import attach_records
from visuotactile.local_feedback_adapter import CENTER_PROFILE, measured_gate
from visuotactile.training_resources import atomic_json
from visuotactile.precision import state_fp32

def detach(value):
    return {key:detach(v) for key,v in value.items()} if isinstance(value,dict) else value.detach()

def pad(rows,start,stop,key):
    selected=[r[key][start:stop] for r in rows]
    result=selected[0].new_zeros(len(rows),stop-start,*selected[0].shape[1:])
    for lane,value in enumerate(selected):
        result[lane,:len(value)]=value
    return result

def main():
    torch.set_num_threads(2);state_fp32();began=time.time();reports=[]
    for role in 'AB':
        root=ROOT/f'sensor_takeover01_local_{role}_e60_attempt01'
        assert read(root/'project_exit.json')['children_reaped']
        rear=root/role/'backend'/role
        data=read(rear/'state_data/data.json');index=read(rear/'nominal/index.json')
        new=data['aggregation']['new_training_ids'];old=data['aggregation']['original_training_ids']
        selected=sorted(new,key=lambda i:(-data['entries'][i]['length'],i))[:2]
        selected+=sorted(old,key=lambda i:(-data['entries'][i]['length'],i))[:2]
        records={}
        for identity in selected:
            path=rear/'nominal'/(identity+'.pt');assert sha256(path)==index['episodes'][identity]['sha256']
            records[identity]=torch.load(path,map_location='cpu',weights_only=False)
        checkpoint=rear/'training/comparison_epoch_60.pt'
        payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
        attach_records(records,data,payload['configuration']['sensor_geometry'])
        model=load_residual(payload,'cpu');assert model.local_feedback_adapter_profile==CENTER_PROFILE
        assert all(p.requires_grad==name.startswith('local_feedback_adapter.') for name,p in model.named_parameters())
        model.eval();cached={};cache_began=time.perf_counter()
        for identity,record in records.items():
            captures={}
            def features_hook(module,args):captures['features']=args[0].detach().clone()
            def parent_hook(module,args,result):captures['parent_raw']=result.detach().clone()
            handles=[model.local_feedback_adapter.net.register_forward_pre_hook(features_hook),
                     model.policy.register_forward_hook(parent_hook)]
            inputs=residual_batch([record],0,len(record['robot']),'cpu')
            try:
                with torch.no_grad():full,_=model(inputs)
            finally:
                for handle in handles:handle.remove()
            assert captures['features'].shape==(*full.shape[:-1],197)
            gate=measured_gate(inputs['sensor_geometry'],CENTER_PROFILE)
            with torch.no_grad():
                reconstructed=torch.where(inputs['valid'][...,None],captures['parent_raw']+model.local_feedback_adapter.net(captures['features'])*gate[...,None],0.)
            assert torch.equal(full,reconstructed)
            cached[identity]={k:v[0].clone() for k,v in captures.items()}
            cached[identity]['gate']=gate[0].clone()
        cache_s=time.perf_counter()-cache_began
        direct=copy.deepcopy(model);fast=copy.deepcopy(model)
        trainable=lambda m:[p for p in m.parameters() if p.requires_grad]
        optimizers=[torch.optim.AdamW(trainable(m),lr=1e-4,weight_decay=1e-4) for m in (direct,fast)]
        source=[records[i] for i in selected];features=[cached[i] for i in selected]
        state=None;steps=[];differences=[];direct_s=fast_s=0.;updates=0
        for start in range(0,max(len(r['robot']) for r in source),32):
            stop=min(start+32,max(len(r['robot']) for r in source));inputs=residual_batch(source,start,stop,'cpu')
            valid=pad(source,start,stop,'supervision_mask').bool()&inputs['valid']
            base=pad(source,start,stop,'base');target=pad(source,start,stop,'target')
            limits=torch.stack([r['limits'] for r in source])[:,None]
            started=time.perf_counter();raw,state=direct(inputs,state);state=detach(state)
            chain=direct.compose_chain(base,raw,None,limits,previous=inputs['robot'][...,58:87])
            loss=direct.objective_components(chain['u_exec'],target,chain['delta'],valid,u_pre=chain['u_pre'],execution_bounds=chain['execution_bounds'])['total']
            if valid.any():
                optimizers[0].zero_grad(set_to_none=True);loss.backward()
                grad_direct=[p.grad.clone() for p in trainable(direct)]
                torch.nn.utils.clip_grad_norm_(trainable(direct),1.);optimizers[0].step()
            direct_s+=time.perf_counter()-started
            started=time.perf_counter()
            raw_fast=torch.where(inputs['valid'][...,None],pad(features,start,stop,'parent_raw')+fast.local_feedback_adapter.net(pad(features,start,stop,'features'))*pad(features,start,stop,'gate')[...,None],0.)
            chain_fast=fast.compose_chain(base,raw_fast,None,limits,previous=inputs['robot'][...,58:87])
            loss_fast=fast.objective_components(chain_fast['u_exec'],target,chain_fast['delta'],valid,u_pre=chain_fast['u_pre'],execution_bounds=chain_fast['execution_bounds'])['total']
            if valid.any():
                optimizers[1].zero_grad(set_to_none=True);loss_fast.backward()
                grad_fast=[p.grad.clone() for p in trainable(fast)]
                torch.nn.utils.clip_grad_norm_(trainable(fast),1.);optimizers[1].step();updates+=1
                steps.append(dict(start=start,legal_ticks=int(valid.sum()),loss_abs=float((loss-loss_fast).abs()),
                    gradient_max_abs=max(float((a-b).abs().max()) for a,b in zip(grad_direct,grad_fast)),
                    parameter_max_abs=max(float((a-b).abs().max()) for a,b in zip(trainable(direct),trainable(fast)))))
            fast_s+=time.perf_counter()-started
            differences.append(dict(raw_max_abs=float((raw-raw_fast).abs().max()),command_max_abs_rad=float((chain['u_exec']-chain_fast['u_exec']).abs().max())))
            if updates>=6:break
        maximum={key:max(x[key] for x in differences) for key in differences[0]}
        maximum.update({key:max(x[key] for x in steps) for key in ['loss_abs','gradient_max_abs','parameter_max_abs']})
        # Report all observed differences before any acceptance decision.
        reports.append(dict(role=role,identities=selected,lengths=[len(r['robot']) for r in source],
            checkpoint_sha256=sha256(checkpoint),discarded_updates=updates,cache_s=cache_s,
            direct_s=direct_s,cached_s=fast_s,maximum_differences=maximum,steps=steps,
            cached_feature_shape=[sum(len(r['robot']) for r in source),197],
            inherited_parameters_frozen=True,source_frames_complete=True))
        del model,direct,fast,optimizers,records,source,cached,features
    assert not torch.cuda.is_initialized()
    atomic_json(ROOT/'sensor_takeover01_frozen_feature_cpu_probe.json',dict(complete=True,utc=time.time(),
        wall_s=time.time()-began,roles=reports,formal_updates=0,new_physics=0,installed=False,
        scope='CPU only, full per-source frozen feature replay versus four-lane chunks, six discarded temporary updates each. Not exact arithmetic, not a production speedup or autonomous improvement.'))
    print(json.dumps(reports))

if __name__=='__main__':main()
