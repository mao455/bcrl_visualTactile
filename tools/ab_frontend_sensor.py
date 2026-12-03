"""Measured sensor-conditioned frontend gate and registered matched learning.

Disposable two-step gates are excluded from the formal60 epochs; formal owners
reload the same original nongeometry parents as correction60. No final tests.
"""
import argparse,copy,json,time,gc
from pathlib import Path
import numpy as np
import torch
from tools.ab_next_stage import ROOT,PROJECT,read
from tools.ab_correction_learning import CACHE
from visuotactile.frontend_sensor import profile,load,install,fuse
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
GEOMETRY=ROOT/'sensor_geometry_cache_correction_v1'

def prepare(epochs=60):
    from visuotactile.trajectory_training import profile as batch_profile,budget
    from visuotactile.latest_takeover_sampling import sampling_plan
    from visuotactile.frozen_visual_io import mapped_profile
    from visuotactile.horizon12 import continuation_profile
    assert read(CACHE/'project_exit.json')['children_reaped'] and read(CACHE/'project_complete.json')['stages']==1
    for role,k in [('A',6),('B',3)]:
        root=ROOT/f'front_geometry_{role}_e{epochs:02d}_attempt01';root.mkdir(exist_ok=False)
        session=read(ROOT/'session.json');session.update(resource_root=str(root),owned_worker_roots=[str(root)],planning_hz=60/k)
        atomic_json(root/'session.json',session)
        for name in ['metadata.json']:(root/name).symlink_to(CACHE/name)
        for data_role in 'AB':
            dest=root/data_role;dest.mkdir()
            atomic_json(dest/'session.json',dict(session,resource_root=str(root)))
            (dest/'shared_resources.json').symlink_to(root/'shared_resources.json')
            for name in ['state_data','cache_index.json']:(dest/name).symlink_to(CACHE/data_role/name,target_is_directory=name=='state_data')
        continuation=read(CACHE/role/'continuation.json');atomic_json(root/role/'continuation.json',continuation)
        if role=='B':atomic_json(root/'horizon12.json',continuation_profile())
        data=read(root/role/'state_data/data.json');_,multiplicities=sampling_plan(data,None)
        atomic_json(root/'full_trajectory_batch.json',dict(profile=batch_profile(),roles={role:dict(**budget(sum(multiplicities.values()),epochs),
            data_sha256=sha256(root/role/'state_data/data.json'),episode_multiplicities=multiplicities)}))
        atomic_json(root/'frontend_sensor_geometry.json',profile(GEOMETRY))
        atomic_json(root/'cuda_allocator_policy.json',dict(version='reclaim_unused_on_low_headroom_v1'))
        atomic_json(root/'training_milestones.json',[epochs]);atomic_json(root/'frozen_visual_io.json',mapped_profile())
        atomic_json(root/'registration.json',dict(utc=time.time(),role=role,H=24 if role=='A' else 12,K=k,ddim=16,
            frontend_epochs=epochs,backend_epochs=epochs,frontend_learning_rate=3e-5,backend_learning_rate=1e-4,
            dataset=read(CACHE/'aggregate_complete.json'),full_history=True,old72_retained=True,all_new_successful_expert_suffixes_shared=True,
            minimum_new_epoch_target=epochs,selection='Fixed final frontend milestone and backend comparison epoch; validation diagnostic only',
            rationale='Correction60 complete autonomy remains1/8 per role, with near-hole alignment failures; feed deployable current estimated geometry to frontend planning',
            comparison='Same parent,78/6 data,decks,affines,60/60 updates as correction60; only new frontend geometry branch and necessarily matched nominal cache',final_test_opened=False))
        stages=[dict(entry='frontend',args=['--root',str(root),'--role',role,'--epochs',str(epochs),'--full-trajectory-batch']),
            dict(entry='ab_correction_finalize',args=['finalize','--root',str(root),'--role',role,'--epochs',str(epochs)]),
            dict(entry='backend_prepare',args=['--root',str(root),'--role',role,'--epochs',str(epochs),'--continue-rear','--planning-stride',str(k),
                '--frozen-visual-io-json',str(root/'frozen_visual_io.json')]),
            dict(entry='backend_cache',args=['--root',str(root/role/'backend')]),
            dict(entry='backend_train',args=['--job','state','--root',str(root/role/'backend'/role),'--output',str(root/role/'backend'/role/'training')])]
        job=PROJECT/'configs/experiments/ab_next_stage_20261203'/f'{root.name}.json'
        atomic_json(job,dict(version='tight_project_job_v1',operation='train',resource_root=str(root),stages=stages))
        gate_root=ROOT/(root.name+'_gate01');gate_root.mkdir(exist_ok=False)
        atomic_json(gate_root/'session.json',dict(session,resource_root=str(gate_root),owned_worker_roots=[str(gate_root)]))
        atomic_json(gate_root/'cuda_allocator_policy.json',dict(version='reclaim_unused_on_low_headroom_v1'))
        gate_job=job.with_name(gate_root.name+'.json')
        atomic_json(gate_job,dict(version='tight_project_job_v1',operation='train',resource_root=str(gate_root),stages=[
            dict(entry='frontend_sensor_check',args=['--root',str(root),'--role',role,'--output',str(gate_root)])]))
        print(json.dumps(dict(role=role,root=str(root),job=str(job),gate_job=str(gate_job),epochs=epochs)))


def check(root,role,output):
    from tools.tight_fresh_train import inputs
    from visuotactile.models.native_dp import load_policy,encode_segment
    from visuotactile.native_data import Episode
    from visuotactile.continuous_vision import encode_dense
    from visuotactile.trajectory_batch import encode_trajectories
    from visuotactile.anchor_sampling import labels
    from visuotactile.precision import state_fp32
    from visuotactile.state_resources import lease_for
    state_fp32();torch.set_num_threads(2);lease=lease_for(output)
    config=load(root);source=read(root/role/'continuation.json')
    assert sha256(source['path'])==source['sha256']
    with lease.block():
        dr,data,records,stats=inputs(root,role)
        payload=torch.load(source['path'],map_location='cpu',weights_only=False)
        model=load_policy(payload,'cuda')
        identities=data['splits']['train'][:2];small=[];episodes=[]
        for identity,n in zip(identities,[25,24]):
            full=records[identity];count=len(full['time'])
            record={k:(v[:n] if torch.is_tensor(v) and v.ndim and len(v)==count else v) for k,v in full.items()}
            ep=Episode(dr,identity,'I-HistoryDP')
            ep.record={k:v[:n] for k,v in ep.record.items()};ep.perception={k:v[:n] for k,v in ep.perception.items()}
            ep.record.update(robot=record['robot'],time=record['time'],sensor_geometry=record['sensor_geometry'])
            small.append(record);episodes.append(ep)
        with torch.no_grad():
            baseline,_=encode_dense(model,small[0],episode=episodes[0])
            g=torch.Generator(device='cuda').manual_seed(7091)
            baseline_plan=model.predict(baseline,g,scheduler_index_mode='host');baseline_rng=g.get_state()
        rng=torch.get_rng_state().clone();cuda_rng=torch.cuda.get_rng_state_all();install(model,config)
        assert torch.equal(rng,torch.get_rng_state())
        assert all(torch.equal(a,b) for a,b in zip(cuda_rng,torch.cuda.get_rng_state_all()))
        assert all(torch.equal(v.cpu(),payload['ema'][k]) for k,v in model.state_dict().items() if not k.startswith('frontend_geometry.'))
        assert all(torch.equal(getattr(model,k).cpu(),v.cpu()) for k,v in stats.items())
        with torch.no_grad():
            zero,anchors=encode_dense(model,small[0],episode=episodes[0])
            g=torch.Generator(device='cuda').manual_seed(7091)
            zero_plan=model.predict(zero,g,scheduler_index_mode='host')
            assert torch.equal(baseline,zero) and torch.equal(baseline_plan,zero_plan) and torch.equal(baseline_rng,g.get_state())
        # Two genuine disposable updates on real labels; formal owner reloads parent.
        opt=torch.optim.AdamW(model.parameters(),lr=3e-5,betas=(.95,.999),weight_decay=1e-6)
        loss_rows=[];noise=torch.Generator(device='cuda').manual_seed(2026120302)
        truth,valid=labels(small[0],anchors,model.horizon)
        for step in range(2):
            lease.check();opt.zero_grad(set_to_none=True)
            condition,_=encode_dense(model,small[0],episode=episodes[0])
            loss=model.loss(condition,truth,valid,noise);loss.backward()
            branch=model.frontend_geometry.net
            last=float(branch[-1].weight.grad.abs().max());first=float(branch[0].weight.grad.abs().max())
            assert torch.isfinite(loss) and last>0 and (step==0 or first>0)
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.);assert torch.isfinite(norm)
            opt.step();loss_rows.append(dict(step=step+1,loss=float(loss),last_gradient_max=last,first_gradient_max=first))
        model.eval();errors=[]
        with torch.no_grad():
            batched=encode_trajectories(model,small,episodes)
            for record,episode,(conditions,indices) in zip(small,episodes,batched):
                dense,da=encode_dense(model,record,episode=episode)
                serial,sa,_=encode_segment(model,episode,0,len(record['time']))
                assert torch.equal(indices,da) and torch.equal(da.cpu(),sa.cpu())
                error=max(float((dense-serial).abs().max()),float((dense-conditions).abs().max()))
                assert error<=3e-5,error;errors.append(error)
            changed=[dict(r) for r in small]
            changed[0]['sensor_geometry']=small[0]['sensor_geometry'].clone()
            changed[0]['sensor_geometry'][13:]+=10.
            future=encode_trajectories(model,changed,episodes)
            assert torch.equal(batched[0][0][:2],future[0][0][:2])
            assert torch.equal(batched[1][0],future[1][0])
            assert not torch.equal(batched[0][0][2:],future[0][0][2:])
        rejected=[]
        for name,value in [('missing',None),('wrong_shape',torch.zeros(3,51)),('nonfinite',torch.full((3,52),float('nan')))]:
            try:fuse(model,zero,value)
            except ValueError:rejected.append(name)
            else:raise AssertionError('Malformed geometry accepted: '+name)
        saved=dict(group=payload['group'],contract=payload['contract'],updates=2,
            model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
            configuration=dict(payload['configuration'],frontend_sensor_geometry=config),
            probe_only=True,formal_training_updates=0,actual_disposable_updates=2)
        saved['ema']=saved['model'];probe=output/'disposable_probe.pt';torch.save(saved,probe)
        restored=load_policy(torch.load(probe,map_location='cpu',weights_only=False),'cuda')
        with torch.no_grad():
            rc,_=encode_dense(restored,small[0],episode=episodes[0]);current,_=encode_dense(model,small[0],episode=episodes[0])
            assert torch.equal(rc,current)
            outputs=[]
            for m in [model,restored]:outputs.append(m.predict(current,torch.Generator(device='cuda').manual_seed(7092),scheduler_index_mode='host'))
            assert torch.equal(*outputs)
        receipt=dict(passed=True,role=role,H=model.horizon,source_sha256=source['sha256'],
            parent_parameters_exact_before_update=True,original_affine_exact=True,initialization_cpu_and_cuda_rng_exact=True,zero_initial_conditions_and_ddim_and_rng_exact=True,
            actual_disposable_updates=2,formal_updates=0,gradient_receipts=loss_rows,strict_reload_conditions_and_ddim_exact=True,
            serial_dense_B2_max_errors=errors,future_isolation_exact=True,lane_isolation_exact=True,
            rejected_geometry=rejected,real_history_frames=[25,24],identities=identities,probe_sha256=sha256(probe),
            inference_cuda_graph=False,profile=config,utc=time.time(),task_success_measured=False)
        atomic_json(output/'result.json',receipt)
        del restored,model,opt,payload,records,episodes,small,condition,loss,saved
        gc.collect();torch.cuda.empty_cache()
    # Independent replay of the six new RGB-D histories, split three per gate.
    import h5py
    from visuotactile.sensor_feedback import OnlineGeometry
    new=[r for r in read(GEOMETRY/'complete.json')['episodes'] if not r.get('reused_exact')]
    assert len(new)==6;parity=[]
    for row in new[0 if role=='A' else 1::2]:
        lease.check();identity=row['identity'];entry=data['entries'][identity]
        cached=np.load(row['cache'])['condition'];observed=[]
        with h5py.File(entry['path']) as f:
            tracker=OnlineGeometry(config['sensor'],json.loads(f.attrs['metadata_json']))
            g=f['episodes'][entry['episode']]
            for t in range(len(cached)):
                image=np.concatenate([g['frames/rgb_u8'][t].astype(np.float32)/255.,g['frames/depth_m'][t]],axis=1)
                observed.append(tracker.observe(image=image,depth_valid=g['frames/depth_valid'][t].astype(bool),
                    proprio=g['obs/proprio'][t],actuator_target_rad=g['obs/actuator_target_rad'][t],episode_id=1,step_id=t))
        assert np.array_equal(cached,np.array(observed)),identity
        parity.append(dict(identity=identity,frames=len(cached),exact=True))
    receipt.update(new_history_parity=parity,utc=time.time())
    atomic_json(output/'result.json',receipt)
    atomic_json(root/'gate.json',dict(passed=True,gate_root=str(output),result_sha256=sha256(output/'result.json'),
        scope='Real sensor cache, parent-preserving initialization, actual disposable updates, strict reload and causal serial/B2 equivalence; no autonomous success claim'))
    print(json.dumps(receipt))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','check']);p.add_argument('--root',type=Path);p.add_argument('--role',choices=['A','B']);p.add_argument('--output',type=Path);a=p.parse_args()
    if a.stage=='prepare':prepare()
    else:check(a.root,a.role,a.output)
