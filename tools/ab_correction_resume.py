"""Prepare new owners preserving the interrupted correction learning age."""
import copy,json,shutil,time
from pathlib import Path
import torch
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.training_resume import VERSION,POLICY,ALLOWED_SOURCES,validate


def prepare():
    sources={str(p):sha256(p) for folder in ['visuotactile','tools'] for p in sorted(Path(folder).rglob('*.py'))}
    for role in 'AB':
        source=ROOT/f'correction_r01_{role}_e60_attempt01';root=ROOT/f'correction_r01_{role}_e60_recovery01'
        assert read(source/'project_exit.json')['children_reaped'] and (source/'project_failure.json').is_file()
        assert 'VRAM reserve; no OOM retry' in (source/'project_stage_00.log').read_text()
        root.mkdir(exist_ok=False)
        session=read(source/'session.json');session.update(resource_root=str(root),owned_worker_roots=[str(root)])
        atomic_json(root/'session.json',session);atomic_json(root/'cuda_allocator_policy.json',POLICY)
        for name in ['metadata.json','gate.json','full_trajectory_batch.json','training_milestones.json','frozen_visual_io.json','horizon12.json']:
            p=source/name
            if p.exists():shutil.copyfile(p,root/name)
        for data_role in 'AB':
            dest=root/data_role;dest.mkdir()
            for name in ['state_data','cache_index.json']:(dest/name).symlink_to((source/data_role/name).resolve(),target_is_directory=name=='state_data')
            atomic_json(dest/'session.json',session);(dest/'shared_resources.json').symlink_to(root/'shared_resources.json')
        shutil.copyfile(source/role/'continuation.json',root/role/'continuation.json')
        old_training=source/role/'training';new_training=root/role/'training'
        shutil.copytree(old_training,new_training)
        checkpoint=new_training/'last.pt';old=torch.load(checkpoint,map_location='cpu',weights_only=False,mmap=True)
        before=old['configuration'];changed=sorted(k for k in set(before['source_sha256'])|set(sources) if before['source_sha256'].get(k)!=sources.get(k))
        assert set(changed)<=ALLOWED_SOURCES
        binding=dict(version=VERSION,checkpoint_sha256=sha256(checkpoint),source_checkpoint=str(old_training/'last.pt'),
            sources_before=before['source_sha256'],sources_after=sources,approved_source_changes=changed,
            source_owner=str(source),source_exit_sha256=sha256(source/'project_exit.json'),utc=time.time(),
            runtime_change='Reclaim only unused cached CUDA allocator blocks before enforcing unchanged4GiB reserve',
            complete_epoch=old['epoch'],durable_updates=old['updates'],original_deadline=session['deadline'])
        expected=copy.deepcopy(before);expected.update(source_sha256=sources,cuda_allocator_policy=POLICY)
        audit=validate(before,expected,binding,checkpoint);atomic_json(root/'runtime_restore.json',binding)
        atomic_json(root/'restore_preflight.json',audit)
        reg=read(source/'registration.json');reg.update(recovery=binding['version'],source_attempt=str(source),
            durable_frontend_epoch=old['epoch'],durable_frontend_updates=old['updates'],utc=time.time())
        atomic_json(root/'registration.json',reg)
        job=read(PROJECT/'configs/experiments/ab_next_stage_20261203'/f'{source.name}.json')
        job=json.loads(json.dumps(job).replace(str(source),str(root)))
        path=PROJECT/'configs/experiments/ab_next_stage_20261203'/f'{root.name}.json';atomic_json(path,job)
        print(json.dumps(dict(role=role,root=str(root),job=str(path),durable_epoch=old['epoch'],durable_updates=old['updates'],source_changes=changed)))

if __name__=='__main__':prepare()
