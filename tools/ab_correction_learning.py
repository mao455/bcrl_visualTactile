"""Verified student corrections -> shared data -> independent complete A/B learning."""
import argparse,copy,json,time,shutil
from pathlib import Path
import torch
from tools.ab_next_stage import ROOT,PROJECT,SOURCE,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
COLLECTION=ROOT/'correction_round01_recovery01'
DATA=COLLECTION/'learning_data_attempt01'
CACHE=COLLECTION/'learning_cache_recovery01'


def closed_entries():
    entries={};receipts=[]
    for role in 'AB':
        root=COLLECTION/f'collect_{role}_attempt01'
        assert read(root/'project_exit.json')['children_reaped']
        assert read(root/'project_complete.json')['stages']==1
        assert read(root/'result.json')['software_complete']
        plan=read(root/'plan.json');results=read(root/'results.json')
        assert len(results)==len(plan['cases'])==8
        assert {x['case'] for x in results}=={c['name'] for c in plan['cases']}
        selected=read(root/'correction_entries.json')
        for name,entry in selected.items():
            result=read(root/name/'result.json');audit=read(root/name/'capture_audit.json')
            assert result['accepted_for_training'] and result['success'] and result['dagger']['expert_takeover_success'] and audit['passed']
            assert name not in entries and entry['split']=='train'
            assert sha256(entry['path'])==entry['source_sha256']
            entries[name]=entry
            receipts.append(dict(role=role,identity=name,expert_valid_ticks=result['dagger']['expert_valid_ticks'],
                actual_switch_tick=result['dagger']['recovery_coverage']['switch_tick'],source_sha256=entry['source_sha256']))
    if len(entries)<4 or sum(r['expert_valid_ticks'] for r in receipts)<500:
        raise ValueError('Insufficient actual correction labels for the registered complete learning cycle; preserve and inspect collection')
    return entries,receipts


def register_data():
    entries,receipts=closed_entries()
    DATA.mkdir(exist_ok=False)
    session=read(ROOT/'session.json');session.update(resource_root=str(DATA),owned_worker_roots=[str(DATA)])
    atomic_json(DATA/'session.json',session)
    atomic_json(DATA/'registration.json',dict(utc=time.time(),new_corrections=len(entries),new_valid_ticks=sum(x['expert_valid_ticks'] for x in receipts),
        admission_receipts=receipts,common_pool=True,original72_retained=True,original30_normalizers_retained=True,
        original6_validation_retained=True,final_test_opened=False,
        source_registry_sha256=sha256(COLLECTION/'training_expansion_registry.json')))
    job=PROJECT/'configs/experiments/ab_next_stage_20261203/correction_r01_data_attempt01.json'
    atomic_json(job,dict(version='tight_project_job_v1',operation='prepare',resource_root=str(DATA),stages=[
        dict(entry='ab_correction_aggregate',args=['aggregate']),
        dict(entry='visual_cache',args=['--root',str(DATA),'--output',str(DATA),'--payload-audit-memo'])]))
    print(json.dumps(dict(job=str(job),corrections=len(entries),new_valid_ticks=sum(x['expert_valid_ticks'] for x in receipts))))


def aggregate():
    from visuotactile.narrow_data import build_dagger_aggregate
    from visuotactile.training_expansion import registry_binding
    entries,receipts=closed_entries();binding=registry_binding(COLLECTION/'training_expansion_registry.json')
    registered=read(DATA/'registration.json');assert registered['admission_receipts']==receipts
    shutil.copyfile(SOURCE/'metadata.json',DATA/'metadata.json')
    selection=read(COLLECTION/'registration.json')['pairs'];counts={}
    for role in 'AB':
        dest=DATA/role;dest.mkdir(exist_ok=False)
        data=build_dagger_aggregate(ROOT/'restored72'/role/'state_data',entries,dest/'state_data',
            'q_reached' if role=='A' else 'u_expert',include_geometry=role=='A',include_frontend_tactile=False,
            training_expansion_registry=binding)
        assert len(data['splits']['train'])==72+len(entries) and len(data['splits']['validation'])==6 and not data['splits']['test']
        assert sha256(dest/'state_data/statistics.pt')==sha256(SOURCE/role/'state_data/statistics.pt')
        pair=selection[role]
        atomic_json(dest/'continuation.json',dict(path=pair['frontend'],sha256=pair['frontend_sha256'],
            statistics_sha256=sha256(dest/'state_data/statistics.pt'),source_root=str(SOURCE/role),reuse_index=str(SOURCE/role/'cache_index.json'),
            target_window_contract='recovery_onset_commit12_v1',learning_rate=3e-5,
            initialization='Selected complete student EMA, fresh AdamW/EMA, immutable original30 affine',
            previous_backend=pair['backend'],previous_backend_sha256=pair['backend_sha256']))
        atomic_json(dest/'session.json',dict(read(DATA/'session.json'),resource_root=str(DATA)))
        counts[role]=dict(train=len(data['splits']['train']),validation=6,normalizer_sha256=sha256(dest/'state_data/statistics.pt'),data_sha256=sha256(dest/'state_data/data.json'))
    atomic_json(DATA/'gate.json',dict(passed=True,inherited_input_gate=str(SOURCE/'gate.json'),inherited_input_gate_sha256=sha256(SOURCE/'gate.json'),
        new_capture_sources=[str(COLLECTION/f'collect_{r}_attempt01') for r in 'AB'],scope='Existing sensor/action path; every new actual suffix already admitted by source/camera/action checks'))
    atomic_json(DATA/'aggregate_complete.json',dict(utc=time.time(),new_valid_ticks=sum(x['expert_valid_ticks'] for x in receipts),new_corrections=len(entries),roles=counts,final_test_opened=False))
    print(json.dumps(read(DATA/'aggregate_complete.json')))


def recover_cache():
    assert read(DATA/'project_exit.json')['children_reaped']
    aggregate=read(DATA/'aggregate_complete.json')
    assert aggregate['new_corrections']==6 and aggregate['new_valid_ticks']==1160
    CACHE.mkdir(exist_ok=False)
    session=read(ROOT/'session.json');session.update(resource_root=str(CACHE),owned_worker_roots=[str(CACHE)])
    atomic_json(CACHE/'session.json',session)
    for name in ['metadata.json','gate.json','registration.json','aggregate_complete.json']:
        shutil.copyfile(DATA/name,CACHE/name)
    for role in 'AB':
        dest=CACHE/role;dest.mkdir();state=dest/'state_data';state.mkdir()
        for source in sorted((DATA/role/'state_data').iterdir()):
            if source.is_file(): (state/source.name).symlink_to(source)
        assert sha256(state/'data.json')==aggregate['roles'][role]['data_sha256']
        assert sha256(state/'statistics.pt')==aggregate['roles'][role]['normalizer_sha256']
        shutil.copyfile(DATA/role/'continuation.json',dest/'continuation.json')
        atomic_json(dest/'session.json',dict(session,resource_root=str(CACHE)))
        (dest/'shared_resources.json').symlink_to(CACHE/'shared_resources.json')
    atomic_json(CACHE/'recovery.json',dict(utc=time.time(),source=str(DATA),aggregate_sha256=sha256(DATA/'aggregate_complete.json'),
        reason='Child FullLease reads its own shared_resources.json; explicit monitor link missing in failed preparation',
        failed_identity_preserved=True,new_optimizer_updates=0,deadline_unchanged=True))
    job=PROJECT/'configs/experiments/ab_next_stage_20261203/correction_r01_cache_recovery01.json'
    atomic_json(job,dict(version='tight_project_job_v1',operation='prepare',resource_root=str(CACHE),stages=[
        dict(entry='visual_cache',args=['--root',str(CACHE),'--output',str(CACHE),'--payload-audit-memo'])]))
    print(json.dumps(dict(job=str(job),root=str(CACHE))))


def prepare_learning(epochs):
    from visuotactile.trajectory_training import profile as batch_profile,budget
    from visuotactile.latest_takeover_sampling import sampling_plan
    from visuotactile.frozen_visual_io import mapped_profile
    from visuotactile.horizon12 import continuation_profile
    assert read(CACHE/'project_exit.json')['children_reaped'] and read(CACHE/'project_complete.json')['stages']==1
    for role,k in [('A',6),('B',3)]:
        root=ROOT/f'correction_r01_{role}_e{epochs:02d}_attempt01';root.mkdir(exist_ok=False)
        session=read(ROOT/'session.json');session.update(resource_root=str(root),owned_worker_roots=[str(root)],planning_hz=60/k)
        atomic_json(root/'session.json',session)
        for name in ['metadata.json','gate.json']:(root/name).symlink_to(CACHE/name)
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
        atomic_json(root/'training_milestones.json',[epochs]);atomic_json(root/'frozen_visual_io.json',mapped_profile())
        atomic_json(root/'registration.json',dict(utc=time.time(),role=role,H=24 if role=='A' else 12,K=k,ddim=16,
            frontend_epochs=epochs,backend_epochs=epochs,frontend_learning_rate=3e-5,backend_learning_rate=1e-4,
            dataset=read(CACHE/'aggregate_complete.json'),full_history=True,old72_retained=True,all_new_successful_expert_suffixes_shared=True,
            minimum_new_epoch_target=epochs,selection='Fixed final frontend milestone and backend comparison epoch; validation diagnostic only',
            rationale='Cadence/same-data rear/estimated geometry have limited complete autonomy; now learn actual student-state corrections through both components',
            comparison='Complete-policy change: new corrective data and frontend+rear updates, no isolated data-only causal claim',final_test_opened=False))
        stages=[dict(entry='frontend',args=['--root',str(root),'--role',role,'--epochs',str(epochs),'--full-trajectory-batch']),
            dict(entry='ab_correction_finalize',args=['finalize','--root',str(root),'--role',role,'--epochs',str(epochs)]),
            dict(entry='backend_prepare',args=['--root',str(root),'--role',role,'--epochs',str(epochs),'--continue-rear','--planning-stride',str(k),
                '--frozen-visual-io-json',str(root/'frozen_visual_io.json')]),
            dict(entry='backend_cache',args=['--root',str(root/role/'backend')]),
            dict(entry='backend_train',args=['--job','state','--root',str(root/role/'backend'/role),'--output',str(root/role/'backend'/role/'training')])]
        job=PROJECT/'configs/experiments/ab_next_stage_20261203'/f'{root.name}.json'
        atomic_json(job,dict(version='tight_project_job_v1',operation='train',resource_root=str(root),stages=stages))
        print(json.dumps(dict(role=role,root=str(root),job=str(job),epochs=epochs)))


def finalize(root,role,epochs):
    from visuotactile.models.native_dp import load_policy
    path=root/role/'training';finished=read(path/'finished.json')
    assert finished['complete'] and finished['epochs']==epochs
    selected=path/f'milestone_epoch_{epochs}.pt';payload=torch.load(selected,map_location='cpu',weights_only=False)
    model=load_policy(payload);assert model.horizon==(24 if role=='A' else 12) and payload['updates']>0
    assert not (path/'validation_best.pt').exists()
    (path/'best.pt').rename(path/'validation_best.pt');(path/'best.pt').symlink_to(selected)
    atomic_json(path/'deployment_selection.json',dict(path=str(selected),sha256=sha256(selected),updates=payload['updates'],utc=time.time(),reason='Registered fixed final epoch; validation best retained separately'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['register-data','aggregate','recover-cache','prepare-learning','finalize']);p.add_argument('--epochs',type=int,default=60);p.add_argument('--root',type=Path);p.add_argument('--role',choices=['A','B']);a=p.parse_args()
    if a.stage=='register-data':register_data()
    elif a.stage=='aggregate':aggregate()
    elif a.stage=='recover-cache':recover_cache()
    elif a.stage=='prepare-learning':prepare_learning(a.epochs)
    else:finalize(a.root,a.role,a.epochs)
