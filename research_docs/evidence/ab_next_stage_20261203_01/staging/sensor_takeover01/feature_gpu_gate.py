"""CUDA discarded-update test for caching a fully frozen parent's local inputs.

Standalone per-source replay is deliberately compared with four-lane chunked
training, so any batch/sequence arithmetic differences are measured explicitly.
This does not install an optimization or contribute formal optimizer updates.
"""
import argparse, copy, gc, json, time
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

def main(output):
    from visuotactile.state_resources import lease_for
    torch.set_num_threads(2);state_fp32();began=time.time();reports=[]
    reg=read(output/'registration.json')
    for path,digest in reg['source_sha256'].items():assert sha256(path)==digest,path
    lease=lease_for(output);assert torch.cuda.is_available()
    def now():torch.cuda.synchronize();return time.perf_counter()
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
        lease.check()
        model=load_residual(payload,'cuda');assert model.local_feedback_adapter_profile==CENTER_PROFILE
        assert all(p.requires_grad==name.startswith('local_feedback_adapter.') for name,p in model.named_parameters())
        import importlib.util
        script=ROOT/'staging/sensor_takeover01/frozen_local_feature_cache_candidate.py'
        spec=importlib.util.spec_from_file_location('staged_feature_cache',script)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        model.eval();cached,cache_receipt=module.build(model,records,lease)
        cache_s=cache_receipt['wall_s']
        direct=copy.deepcopy(model);fast=copy.deepcopy(model)
        trainable=lambda m:[p for p in m.parameters() if p.requires_grad]
        optimizers=[torch.optim.AdamW(trainable(m),lr=1e-4,weight_decay=1e-4) for m in (direct,fast)]
        source=[records[i] for i in selected];features=[cached[i] for i in selected]
        from visuotactile.residual_tick_window import ResidualTickWindow,TICK_WINDOW_CONTRACT
        windows=[ResidualTickWindow(TICK_WINDOW_CONTRACT) for _ in range(2)]
        state=None;steps=[];differences=[];direct_s=fast_s=0.;updates=0
        for start in range(0,max(len(r['robot']) for r in source),32):
            lease.check()
            stop=min(start+32,max(len(r['robot']) for r in source));inputs=residual_batch(source,start,stop,'cuda')
            valid=pad(source,start,stop,'supervision_mask').cuda().bool()&inputs['valid']
            base=pad(source,start,stop,'base').cuda();target=pad(source,start,stop,'target').cuda()
            limits=torch.stack([r['limits'] for r in source])[:,None].cuda()
            started=now();raw,state=direct(inputs,state);state=detach(state)
            chain=direct.compose_chain(base,raw,None,limits,previous=inputs['robot'][...,58:87])
            loss=direct.objective_components(chain['u_exec'],target,chain['delta'],valid,u_pre=chain['u_pre'],execution_bounds=chain['execution_bounds'])['total']
            if valid.any():
                windows[0].backward(loss,optimizers[0],weight_mass=float(valid.sum()),supervised_ticks=int(valid.sum()),contact_ticks=0,history_ticks=int(inputs['valid'].sum()),weight_report={})
            direct_s+=now()-started
            started=now()
            raw_fast=module.forward(fast,cached,selected,start,stop,inputs['valid'])
            chain_fast=fast.compose_chain(base,raw_fast,None,limits,previous=inputs['robot'][...,58:87])
            loss_fast=fast.objective_components(chain_fast['u_exec'],target,chain_fast['delta'],valid,u_pre=chain_fast['u_pre'],execution_bounds=chain_fast['execution_bounds'])['total']
            if valid.any():
                windows[1].backward(loss_fast,optimizers[1],weight_mass=float(valid.sum()),supervised_ticks=int(valid.sum()),contact_ticks=0,history_ticks=int(inputs['valid'].sum()),weight_report={})
            fast_s+=now()-started
            if windows[0].pending and (windows[0].ready or stop==max(len(r['robot']) for r in source)):
                assert windows[1].report['supervised_ticks']==windows[0].report['supervised_ticks']
                gradient_error=max(float((a.grad-b.grad).abs().max()) for a,b in zip(trainable(direct),trainable(fast)))
                update_reports=[]
                for model_to_update,optimizer,window in zip((direct,fast),optimizers,windows):
                    update_reports.append(window.step(model_to_update,optimizer))
                for key in ['supervised_ticks','history_ticks','loss_weight_mass','window_chunks','fixed_denominator','group_tail']:
                    assert update_reports[0][key]==update_reports[1][key]
                updates+=1
                steps.append(dict(start=start,legal_ticks=update_reports[0]['supervised_ticks'],loss_abs=abs(update_reports[0]['loss']-update_reports[1]['loss']),gradient_max_abs=gradient_error,parameter_max_abs=max(float((a-b).abs().max()) for a,b in zip(trainable(direct),trainable(fast)))))
            differences.append(dict(raw_max_abs=float((raw-raw_fast).abs().max()),command_max_abs_rad=float((chain['u_exec']-chain_fast['u_exec']).abs().max())))
            atomic_json(output/'progress.json',dict(role=role,start=start,temporary_updates=updates))
            if updates>=6:break
        assert updates==6
        maximum={key:max(x[key] for x in differences) for key in differences[0]}
        maximum.update({key:max(x[key] for x in steps) for key in ['loss_abs','gradient_max_abs','parameter_max_abs']})
        maximum['finite']=all(torch.isfinite(p).all().item() for p in trainable(fast)+trainable(direct))
        acceptance=reg['acceptance']
        accepted=(maximum['finite'] and maximum['command_max_abs_rad']<=acceptance['command_atol_rad']
            and maximum['raw_max_abs']<=acceptance['raw_atol'] and maximum['loss_abs']<=acceptance['loss_atol'])
        # Preserve actual arithmetic errors before applying the registered gate.
        reports.append(dict(role=role,identities=selected,lengths=[len(r['robot']) for r in source],
            checkpoint_sha256=sha256(checkpoint),discarded_updates=updates,cache_s=cache_s,
            direct_s=direct_s,cached_s=fast_s,maximum_differences=maximum,steps=steps,
            cached_feature_shape=[sum(len(r['robot']) for r in source),197],
            inherited_parameters_frozen=True,source_frames_complete=True,passed=accepted))
        atomic_json(output/'roles_partial.json',reports)
        del model,direct,fast,optimizers,records,source,cached,features
        gc.collect();torch.cuda.empty_cache()
    atomic_json(output/'result.json',dict(complete=True,passed=all(r['passed'] for r in reports),utc=time.time(),
        wall_s=time.time()-began,roles=reports,formal_updates=0,new_physics=0,installed=False,
        scope='CUDA float32, full per-source frozen feature replay versus four-lane chunks, six native128-label-window discarded temporary updates each; update receipt populations matched. Not exact arithmetic, not an end-to-end production speedup or autonomous improvement.'))
    print(json.dumps(reports))
    assert all(r['passed'] for r in reports),'CUDA gate rejected; observations retained'

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    main(parser.parse_args().output)
