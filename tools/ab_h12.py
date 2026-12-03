"""Register bounded genuine H12 learning with independent role owners."""
import argparse,copy,json,time
from pathlib import Path
import torch
from tools.ab_next_stage import ROOT,SOURCE,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.horizon12 import profile,initialize_frontend


def prepare():
    from visuotactile.trajectory_training import profile as batch_profile,budget
    from visuotactile.latest_takeover_sampling import sampling_plan
    from visuotactile.frozen_visual_io import mapped_profile
    roots=[]
    for role,k in [('A',6),('B',3)]:
        root=ROOT/f'h12_{role.lower()}_k{k:02d}_e08_attempt01'
        if root.exists():raise FileExistsError(root)
        root.mkdir();roots.append(str(root))
        session=copy.deepcopy(read(ROOT/'session.json'))
        session.update(resource_root=str(root),owned_worker_roots=[str(root)],planning_hz=60/k)
        atomic_json(root/'session.json',session)
        atomic_json(root/'horizon12.json',profile())
        (root/'metadata.json').symlink_to(SOURCE/'metadata.json')
        for data_role in ['A','B']:
            dest=root/data_role;dest.mkdir()
            (dest/'state_data').symlink_to(ROOT/'restored72'/data_role/'state_data',target_is_directory=True)
            (dest/'cache_index.json').symlink_to(SOURCE/data_role/'cache_index.json')
        front=SOURCE/role/'training/best.pt';rear=SOURCE/role/'backend'/role/'training/best.pt'
        data=read(root/role/'state_data/data.json')
        prior=copy.deepcopy(read(SOURCE/role/'continuation.json'))
        prior.update(path=str(front),sha256=sha256(front),previous_backend=str(rear),
            previous_backend_sha256=sha256(rear),source_root=str(SOURCE/role),
            initialization='Explicit H24 EMA transfer into true H12; fresh AdamW/EMA; fixed original30 affine')
        atomic_json(root/role/'continuation.json',prior)
        _,multiplicities=sampling_plan(data,None)
        atomic_json(root/'full_trajectory_batch.json',dict(profile=batch_profile(),roles={role:dict(
            **budget(sum(multiplicities.values()),8),data_sha256=sha256(root/role/'state_data/data.json'),episode_multiplicities=multiplicities)}))
        atomic_json(root/'training_milestones.json',[8])
        atomic_json(root/'frozen_visual_io.json',mapped_profile())
        atomic_json(root/'registration.json',dict(version='genuine_h12_first_learning_v1',utc=time.time(),
            role=role,H=12,K=k,frontend_epochs=8,backend_epochs=8,frontend_learning_rate=prior['learning_rate'],
            backend_learning_rate=1e-4,training_anchor_stride=12,ddim=16,backend_memory_tokens=45,
            data='Unchanged72 train +6 validation; original30 affines; actual expert suffix masks',
            selection='Fixed frontend milestone_epoch_8.pt and backend comparison_epoch_8.pt; no validation checkpoint selection',
            source_frontend=dict(path=str(front),sha256=sha256(front)),source_backend=dict(path=str(rear),sha256=sha256(rear)),
            comparison='Same role cadence and eight backend epochs as matched H24; H12 frontend additionally adapted8 epochs. No claim of isolated H-only causal effect.',
            scope='Single H12 cadence per role, preserving selected A-K6/B-K3; no full horizon/cadence grid',
            new_baseline=False,final_test_opened=False))
        stages=[dict(entry='h12_check',args=['--root',str(root),'--role',role]),
            dict(entry='frontend',args=['--root',str(root),'--role',role,'--epochs','8','--full-trajectory-batch']),
            dict(entry='h12_finalize_frontend',args=['--root',str(root),'--role',role]),
            dict(entry='backend_prepare',args=['--root',str(root),'--role',role,'--epochs','8','--continue-rear',
                '--planning-stride',str(k),'--frozen-visual-io-json',str(root/'frozen_visual_io.json')]),
            dict(entry='backend_cache',args=['--root',str(root/role/'backend')]),
            dict(entry='backend_train',args=['--job','state','--root',str(root/role/'backend'/role),'--output',str(root/role/'backend'/role/'training')])]
        job=PROJECT/'configs/experiments/ab_next_stage_20261203'/f'{root.name}.json'
        atomic_json(job,dict(version='tight_project_job_v1',operation='train',resource_root=str(root),stages=stages))
        print(json.dumps(dict(role=role,root=str(root),job=str(job))))
    atomic_json(ROOT/'h12_registration.json',dict(roots=roots,parallel='Independent A/B owners sharing single GPU; measure actual overlap and RAM before increasing concurrency',utc=time.time()))


def check(root,role):
    from tools.tight_fresh_train import inputs,new_model
    from visuotactile.native_data import Episode
    from visuotactile.continuous_vision import encode_dense
    from visuotactile.anchor_sampling import labels
    from visuotactile.precision import state_fp32
    state_fp32();torch.set_num_threads(2)
    dr,data,records,stats=inputs(root,role)
    source=read(root/role/'continuation.json');payload=torch.load(source['path'],map_location='cpu',weights_only=False)
    assert sha256(source['path'])==source['sha256']
    model=new_model(role,stats,12).eval()
    audit=initialize_frontend(model,payload,profile())
    identity=data['splits']['train'][0];record=records[identity]
    episode=Episode(dr,identity,'I-HistoryDP')
    with torch.no_grad():
        conditions,anchors=encode_dense(model,record,episode=episode,stop=25)
        counts=[];handle=model.denoiser.register_forward_pre_hook(lambda m,a:counts.append(list(a[0].shape)))
        prediction=model.predict(conditions,torch.Generator(device='cuda').manual_seed(7091),scheduler_index_mode='host')
        handle.remove();truth,valid=labels(record,anchors,12)
    assert prediction.shape==truth.shape==(3,12,29) and torch.isfinite(prediction).all()
    assert len(counts)==16 and all(c==[3,12,29] for c in counts)
    # Exact endpoint/tail supervision from the real source record.
    tail=len(record['time'])-2;_,tailmask=labels(record,torch.tensor([tail],device='cuda'),12)
    assert not tailmask[0,2:].any()
    atomic_json(root/'gate.json',dict(passed=True,utc=time.time(),identity=identity,
        inherited_input_gate=str(SOURCE/'gate.json'),inherited_input_gate_sha256=sha256(SOURCE/'gate.json'),
        actual_h12_ddim_shapes=counts,actual_real_history_frames=25,tail_padding_no_supervision=True,
        initialization=audit,scope='Real source loading/25frame causal history and genuine12-slot DDIM16; no task-success claim'))
    print(json.dumps(read(root/'gate.json')))


def finalize(root,role):
    training=root/role/'training'
    finished=read(training/'finished.json');assert finished['epochs']==8 and finished['complete']
    selected=training/'milestone_epoch_8.pt';payload=torch.load(selected,map_location='cpu',weights_only=False)
    from visuotactile.models.native_dp import load_policy
    model=load_policy(payload);assert model.horizon==12 and payload['updates']>0
    preserved=training/'validation_best.pt'
    if preserved.exists():raise FileExistsError(preserved)
    (training/'best.pt').rename(preserved)
    (training/'best.pt').symlink_to(selected)
    atomic_json(training/'deployment_selection.json',dict(path=str(selected),sha256=sha256(selected),
        reason='Preregistered final epoch8; validation_best preserved separately',updates=payload['updates'],utc=time.time()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','check','finalize']);p.add_argument('--root',type=Path);p.add_argument('--role',choices=['A','B']);a=p.parse_args()
    if a.stage=='prepare':prepare()
    elif a.stage=='check':check(a.root,a.role)
    else:finalize(a.root,a.role)
