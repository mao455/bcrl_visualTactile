"""Rebuild deleted numeric caches from the registered, retained 72+6 sources."""
import json
import shutil
import time
from pathlib import Path

import torch

from tools.ab_next_stage import ROOT, SOURCE, read
from visuotactile.checkpointing import save
from visuotactile.compact import sha256
from visuotactile.narrow_data import record, dagger_record, actual_configuration_labels
from visuotactile.training_resources import atomic_json


def rebuild():
    out=ROOT/'restored72'
    if out.exists():
        raise FileExistsError('Preserve prior restoration attempt')
    out.mkdir()
    began=time.time()
    original={role:read(SOURCE/role/'state_data/data.json') for role in ['A','B']}
    ids=original['A']['splits']['train']+original['A']['splits']['validation']
    assert len(ids)==78 and len(set(ids))==78
    assert not original['A']['splits']['test'] and not original['B']['splits']['test']
    assert original['A']['splits']==original['B']['splits']
    assert original['A']['entries']==original['B']['entries']
    records={};receipts=[]
    for i,identity in enumerate(ids):
        entry=original['A']['entries'][identity]
        digest=sha256(entry['path'])
        if digest!=entry['source_sha256']:
            raise ValueError('Original trajectory changed: '+identity)
        if entry.get('trajectory_kind')=='expert_takeover_v1':
            row,_,_=dagger_record(entry,include_geometry=False)
        else:
            key,metadata,row=record(entry['path'],episode=entry['episode'],privileged=False)
            assert key==entry['episode'] and len(row['time'])==entry['length']
            assert metadata['dataset_split']==entry['split']
            row['q_reached'],_=actual_configuration_labels(entry)
            row.update(u_expert=row['command'],supervision_mask=torch.ones(len(row['time']),dtype=torch.bool),
                control_segment=torch.zeros(len(row['time']),dtype=torch.long))
        expected={'robot','command','time','joint_limits','q_reached','u_expert','supervision_mask','control_segment'}
        assert set(row)==expected and row['robot'].shape==(entry['length'],178)
        records[identity]=row
        receipts.append(dict(identity=identity,source_sha256=digest,ticks=len(row['time']),
            supervised_ticks=int(row['supervision_mask'].sum()),kind=entry.get('trajectory_kind','complete_expert')))
        atomic_json(out/'progress.json',dict(complete=i+1,total=len(ids),identity=identity,utc=time.time()))
    for role in ['A','B']:
        dest=out/role/'state_data';dest.mkdir(parents=True)
        for name in ['data.json','statistics.pt']:
            shutil.copyfile(SOURCE/role/'state_data'/name,dest/name)
            assert sha256(dest/name)==sha256(SOURCE/role/'state_data'/name)
        (dest/'perception').symlink_to(SOURCE/role/'state_data/perception',target_is_directory=True)
        shutil.copyfile(SOURCE/role/'cache_index.json',out/role/'cache_index.json')
        save(dest/'numeric.pt',dict(contract=original[role]['contract'],
            data_sha256=sha256(dest/'data.json'),records=records))
        from visuotactile.native_data import visual_records
        loaded=visual_records(dest,ids,'G00')
        for identity in ids:
            source=records[identity];actual=loaded[identity]
            for key in ['robot','command','time','joint_limits','supervision_mask','control_segment']:
                assert torch.equal(actual[key],source[key]),(role,identity,key)
            assert torch.equal(actual['clean_sample'],source['q_reached' if role=='A' else 'u_expert'])
        del loaded
    atomic_json(out/'complete.json',dict(version='restored_original72_numeric_v1',utc=time.time(),
        elapsed_s=time.time()-began,source=str(SOURCE),train=72,validation=6,test_opened=0,
        original_files_written=0,normalizers_refit=False,records=receipts,
        artifacts={str(p.relative_to(out)):sha256(p) for role in ['A','B']
            for p in [out/role/'state_data/data.json',out/role/'state_data/statistics.pt',
                      out/role/'state_data/numeric.pt',out/role/'cache_index.json']}))
    print(json.dumps(dict(root=str(out),episodes=78,complete=True)),flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    rebuild()
