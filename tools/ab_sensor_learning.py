"""Bounded sensor-feedback learning and equal-update control on frozen H24/K."""
import argparse,copy,json,subprocess,time
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.sensor_feedback import profile
from visuotactile.training_resources import atomic_json


def prepare():
    learning=ROOT/'matched_h24_e08_recovery01'
    assert read(learning/'project_exit.json')['children_reaped']
    assert read(ROOT/'sensor_online_parity.json')['passed']
    sensor=profile(ROOT/'sensor_geometry_cache_v1')
    jobs=[]
    for role,k in [('A',6),('B',3)]:
        root=ROOT/f'sensor_{role.lower()}_k{k:02d}_e08_attempt01'
        if root.exists():raise FileExistsError(root)
        source=learning/role/'backend'/role
        parent=source/'training/comparison_epoch_8.pt'
        root.mkdir();stages=[]
        session=read(ROOT/'session.json');session.update(resource_root=str(root),owned_worker_roots=[str(root)])
        atomic_json(root/'session.json',session)
        registration=dict(version='sensor_feedback_matched_learning_v1',utc=time.time(),role=role,H=24,K=k,
            source_backend=str(parent),source_backend_sha256=sha256(parent),
            source_evidence=str(ROOT/'matched_audit/summary.json'),source_evidence_sha256=sha256(ROOT/'matched_audit/summary.json'),
            reason='Cadence plus matching rear learning did not increase successes; evaluate deployable estimated geometry in learned feedback',
            data='Same72 training and6 validation; original30 command normalizer; actual legal expert labels and full causal prefix',
            variants=['equal_update_control','sensor_geometry'],epochs=8,learning_rate=1e-4,
            selection='Fixed comparison_epoch_8.pt for both variants; no validation checkpoint selection',
            frontend='Frozen H24/DDIM16 accepted frontend; same current K cache reused byte for byte',
            initialization='Same matchedH24 rear; sensor adds zero-output52D feedback embedding; all old tensors retained',
            unchanged='Action/execution/loss/normalizers/cadence/dataset/8complete epochs',
            sensor_profile=sensor,development=read(ROOT/'registration.json')['seeds']['development'],
            final_test_opened=False,expert_used_at_inference=False)
        atomic_json(root/'registration.json',registration)
        for variant in ['equal_update_control','sensor_geometry']:
            dest=root/variant/role;dest.mkdir(parents=True);(dest/'training').mkdir()
            for name in ['state_data','nominal']:(dest/name).symlink_to(source/name,target_is_directory=True)
            cfg=read(source/'configuration.json');v=cfg['residual_pair']
            prior=copy.deepcopy(v['continuation_from']);prior.update(path=str(parent),sha256=sha256(parent))
            v.update(continuation_from=prior,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                source_sha256={str(p):sha256(p) for folder in ['tools','visuotactile'] for p in sorted((PROJECT/folder).rglob('*.py'))})
            if variant=='sensor_geometry':v['sensor_geometry']=sensor
            local_session=read(source/'session.json');local_session.update(resource_root=str(root),owned_worker_roots=[str(root)],residual_pair=v)
            atomic_json(dest/'session.json',local_session);atomic_json(dest/'configuration.json',cfg)
            atomic_json(dest/'cache_reuse.json',dict(source=str(source/'nominal'),
                index_sha256=sha256(source/'nominal/index.json'),data_sha256=sha256(source/'state_data/data.json'),
                rationale='Exact same frozen frontend SHA, data, K, residual command affine and plan horizon; independent optional sensor cache is additive',
                original_cache_written=False))
            stages.append(dict(entry='backend_train',args=['--job','state','--root',str(dest),'--output',str(dest/'training')]))
        job=PROJECT/'configs/experiments/ab_next_stage_20261203'/f'{root.name}.json'
        atomic_json(job,dict(version='tight_project_job_v1',operation='train',resource_root=str(root),stages=stages))
        jobs.append(dict(role=role,root=str(root),job=str(job)))
    atomic_json(ROOT/'sensor_learning_registration.json',dict(jobs=jobs,utc=time.time(),
        plan='A/B independent owners concurrently; within each owner control and conditioned variant sequential',
        cache_preprocessing_receipt=str(ROOT/'sensor_geometry_cache_v1/complete.json')))
    print(json.dumps(jobs))

if __name__=='__main__':prepare()
