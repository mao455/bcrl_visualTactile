"""Verified student corrections -> shared data -> independent complete A/B learning."""
import argparse,copy,json,time,shutil
from pathlib import Path
import torch
from tools.ab_next_stage import ROOT,PROJECT,SOURCE,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
COLLECTION=ROOT/'correction_round04_attempt01'
PREVIOUS=ROOT/'correction_round03_attempt01/learning_data_attempt01'
DATA=COLLECTION/'learning_data_attempt01'
CACHE=DATA


def closed_entries():
    audit=read(COLLECTION/'audit_v1/summary.json');assert audit['complete'] and audit['all_attempts_reaped']
    entries={};receipts=[]
    for role in 'AB':
        completed=[p for p in COLLECTION.glob(f'collect_{role}_attempt*') if (p/'project_complete.json').exists()]
        assert len(completed)==1,(role,completed)
        root=completed[0]
        assert read(root/'project_exit.json')['children_reaped']
        assert read(root/'project_complete.json')['stages']==1
        assert read(root/'result.json')['software_complete']
        plan=read(root/'plan.json');results=read(root/'results.json')
        assert len(results)==len(plan['cases'])==16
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
    if len(entries)<1 or sum(r['expert_valid_ticks'] for r in receipts)<1:
        raise ValueError('No successful late expert recovery labels; preserve and inspect collection')
    return entries,receipts


def register_data():
    entries,receipts=closed_entries()
    DATA.mkdir(exist_ok=False)
    session=read(ROOT/'session.json');session.update(resource_root=str(DATA),owned_worker_roots=[str(DATA)])
    atomic_json(DATA/'session.json',session)
    atomic_json(DATA/'registration.json',dict(utc=time.time(),new_corrections=len(entries),new_valid_ticks=sum(x['expert_valid_ticks'] for x in receipts),
        admission_receipts=receipts,common_pool=True,original92_retained=True,original30_normalizers_retained=True,
        original6_validation_retained=True,final_test_opened=False,
        source_registry_sha256=sha256(COLLECTION/'training_expansion_registry.json')))
    job=PROJECT/'configs/experiments/ab_next_stage_20261203/correction_r04_data_attempt01.json'
    atomic_json(job,dict(version='tight_project_job_v1',operation='prepare',resource_root=str(DATA),stages=[
        dict(entry='ab_correction_r04_aggregate',args=['aggregate']),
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
        data=build_dagger_aggregate(PREVIOUS/role/'state_data',entries,dest/'state_data',
            'q_reached' if role=='A' else 'u_expert',include_geometry=role=='A',include_frontend_tactile=False,
            training_expansion_registry=binding)
        assert len(data['splits']['train'])==167+len(entries) and len(data['splits']['validation'])==6 and not data['splits']['test']
        assert sha256(dest/'state_data/statistics.pt')==sha256(SOURCE/role/'state_data/statistics.pt')
        pair=selection[role]
        atomic_json(dest/'continuation.json',dict(path=pair['frontend'],sha256=pair['frontend_sha256'],
            statistics_sha256=sha256(dest/'state_data/statistics.pt'),source_root=str(PREVIOUS/role),reuse_index=str(PREVIOUS/role/'cache_index.json'),
            target_window_contract='recovery_onset_commit12_v1',learning_rate=3e-5,
            initialization='Data binding only; next local-head registration uses original frozen parent, not collection local head',
            previous_backend=pair['backend'],previous_backend_sha256=pair['backend_sha256'],
            sensor_geometry_continuation='preserve_trained_geometry_rebind_cache_v1'))
        atomic_json(dest/'session.json',dict(read(DATA/'session.json'),resource_root=str(DATA)))
        (dest/'shared_resources.json').symlink_to(DATA/'shared_resources.json')
        counts[role]=dict(train=len(data['splits']['train']),validation=6,normalizer_sha256=sha256(dest/'state_data/statistics.pt'),data_sha256=sha256(dest/'state_data/data.json'))
    atomic_json(DATA/'gate.json',dict(passed=True,inherited_input_gate=str(SOURCE/'gate.json'),inherited_input_gate_sha256=sha256(SOURCE/'gate.json'),
        new_capture_sources=[str(p) for r in 'AB' for p in COLLECTION.glob(f'collect_{r}_attempt*') if (p/'project_complete.json').exists()],scope='Existing sensor/action path; every new actual suffix already admitted by source/camera/action checks'))
    atomic_json(DATA/'aggregate_complete.json',dict(utc=time.time(),new_valid_ticks=sum(x['expert_valid_ticks'] for x in receipts),new_corrections=len(entries),roles=counts,final_test_opened=False))
    print(json.dumps(read(DATA/'aggregate_complete.json')))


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
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['register-data','aggregate']);a=p.parse_args()
    if a.stage=='register-data':register_data()
    else:aggregate()
