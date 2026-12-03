"""Register one bounded matched-cadence learning comparison before running it."""
import argparse
import copy
import json
import time
from pathlib import Path

from tools.ab_next_stage import ROOT, SOURCE, PROJECT, read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.frozen_visual_io import mapped_profile


def prepare(recovery=False):
    identity = 'matched_h24_e08_recovery01' if recovery else 'matched_h24_e08'
    root = ROOT / identity
    data_source = ROOT / 'restored72' if recovery else SOURCE
    if recovery:
        restored = read(data_source / 'complete.json')
        assert restored['train'] == 72 and restored['validation'] == 6
        assert restored['test_opened'] == restored['original_files_written'] == 0
        assert len(restored['records']) == 78
        for role in ['A', 'B']:
            assert (data_source / role / 'state_data/numeric.pt').is_file()
            for name in ['state_data/data.json', 'state_data/statistics.pt', 'cache_index.json']:
                assert sha256(data_source / role / name) == sha256(SOURCE / role / name)
    if root.exists():
        raise FileExistsError('Learning identity already registered; preserve all attempts')
    summary = read(ROOT / 'cadence_audit/summary.json')
    assert summary['opportunities'] == 48
    assert all(s['legal_complete'] == 8 for s in summary['summaries'])
    registration = dict(version='ab_matched_learning_v1', utc=time.time(),
        evidence=str(ROOT/'cadence_audit/summary.json'),
        evidence_sha256=sha256(ROOT/'cadence_audit/summary.json'),
        roles={'A':dict(horizon=24, K=6), 'B':dict(horizon=24, K=3)},
        selection_reason='A K6: 2/8 strict and 5/8 first subgoal; B K3: 1/8 strict and 4/8 first subgoal. Small development evidence, no superiority claim.',
        data='Frozen original 72 training + 6 validation; retain original30 normalizers and legal suffix masks',
        frontend='Frozen accepted H24 role-specific parameters and DDIM16',
        backend='Continue each accepted rear; matching newly generated cadence cache; fresh AdamW optimizer',
        epochs=8, learning_rate=1e-4, weight_decay=1e-4,
        selection='Fixed final comparison_epoch_8.pt; validation diagnostic only',
        reason_for_budget='Bounded first learning cycle on 72 trajectories; preserve remaining window for genuine H12 and evidence-directed control learning, not repeated same-data epochs',
        control='Existing untrained-at-new-K cadence development; no equal-update K12 control in this cycle, so no isolated attribution of learning versus cadence',
        development_families=read(ROOT/'registration.json')['seeds']['development'],
        evaluation='New policy opportunities on the same opened development families, no replay of consumed old-policy identities',
        independent_final='Remains unopened until final model/configuration/selection freeze',
        next_decision='Compare complete autonomous strict successes, retained successes and failure stages after training; limited gain triggers control-learning/data investigation')
    if recovery:
        registration.update(recovery_of=str(ROOT/'matched_h24_e08'),
            recovery_reason='First owner failed before cache generation or optimization: historical numeric.pt absent. Reconstructed from 78 original SHA-verified HDF5 sources; original metadata/statistics retained byte for byte.',
            data_restore_receipt=str(data_source/'complete.json'),
            data_restore_sha256=sha256(data_source/'complete.json'))
    root.mkdir()
    atomic_json(root/'registration.json', registration)
    session=copy.deepcopy(read(ROOT/'session.json'))
    session.update(resource_root=str(root),owned_worker_roots=[str(root)],
        learning_registration_sha256=sha256(root/'registration.json'))
    atomic_json(root/'session.json',session)
    atomic_json(root/'frozen_visual_io.json',mapped_profile())
    identities={}
    stages=[]
    for role,K in [('A',6),('B',3)]:
        dest=root/role; dest.mkdir(); (dest/'training').mkdir()
        for name in ['state_data','cache_index.json']:
            (dest/name).symlink_to(data_source/role/name,target_is_directory=name=='state_data')
        front=SOURCE/role/'training/best.pt';rear=SOURCE/role/'backend'/role/'training/best.pt'
        (dest/'training/best.pt').symlink_to(front)
        atomic_json(dest/'backend_continuation.json',dict(previous_backend=str(rear),
            previous_backend_sha256=sha256(rear),sha256=sha256(front)))
        identities[role]={str(p):sha256(p) for p in [front,rear,SOURCE/role/'state_data/data.json',
            SOURCE/role/'state_data/statistics.pt',SOURCE/role/'cache_index.json']}
        stages += [dict(entry='backend_prepare', args=['--root',str(root),'--role',role,
            '--epochs','8','--continue-rear','--planning-stride',str(K),
            '--frozen-visual-io-json',str(root/'frozen_visual_io.json')]),
            dict(entry='backend_cache',args=['--root',str(dest/'backend')]),
            dict(entry='backend_train',args=['--job','state','--root',str(dest/'backend'/role),
                '--output',str(dest/'backend'/role/'training')])]
    atomic_json(root/'protected_identities.json',identities)
    atomic_json(root/'source_sha256.json',{str(p):sha256(p) for folder in ['tools','visuotactile']
        for p in sorted(Path(folder).rglob('*.py'))})
    config=PROJECT/'configs/experiments/ab_next_stage_20261203'/f'{identity}.json'
    atomic_json(config,dict(version='tight_project_job_v1',operation='train',resource_root=str(root),stages=stages))
    print(json.dumps(dict(root=str(root),job=str(config),registration=registration),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['prepare'])
    parser.add_argument('--recovery', action='store_true')
    args = parser.parse_args()
    prepare(recovery=args.recovery)
