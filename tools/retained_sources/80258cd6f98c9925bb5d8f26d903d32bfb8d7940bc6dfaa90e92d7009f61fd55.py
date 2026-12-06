"""CPU-only fixtures for explicit continuation; no real owner or GPU starts."""
import json
from pathlib import Path
import sys
import pytest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import run_backend_recovery07 as m


def test_backend_only_job_matches_exact_watcher_owner():
    import shared_capacity07 as watch
    job=m.backend_job()
    spec=next(row for row in watch.specs(m.ROOT,m.CONFIG) if row['name']=='backend_recovery07')
    assert spec['owner']==m.OWNER and spec['job']==m.JOB
    assert spec['module']==m.WORKER_MODULE
    assert job['resource_root']==str(spec['owner'])
    assert len(job['stages'])==1
    assert job['stages'][0]['entry']=='paired_backend_recovery07'


def test_no_completed_stage_replays_and_guard_precedes_evaluation():
    rows=list(m.stages()); names=[row[0] for row in rows]
    assert names==['train_backend_recovery07','verify_final_actual_training',
        'prepare_development','evaluate_development','summarize_development',
        'prepare_test','evaluate_test','summarize_test','audit_collection_cuda_noise_recovery05']
    assert not any('frontend' in repr(row) or 'cache_own_observations' in repr(row) or 'preflight_learning' in repr(row) for row in rows)
    assert rows[0][1]==['-m',m.WORKER_MODULE,'project','train','--job',str(m.JOB)]
    assert rows[1][1][-1]==str(m.HERE/'presealed_guard_main_recovery07.json')
    assert all('--reconstruct-cuda-noise' in args and gpu for name,args,gpu in rows if name.startswith('summarize_'))


@pytest.fixture
def completed_dp(tmp_path):
    for role in 'AB':
        p=tmp_path/'learning'/role/'training';p.mkdir(parents=True)
        (p/'best.pt').write_bytes(b'fixture final dp '+role.encode())
        (p/'last.pt').write_bytes((p/'best.pt').read_bytes())
        value=dict(epoch=60,update=10200,checkpoint_sha256=m.original.digest(p/'best.pt'),
            final_sha256=m.original.digest(p/'last.pt'),selection='preregistered_epoch60_only',validation_used_for_selection=False)
        (p/'deployment.json').write_text(json.dumps(value))
        (p/'finished.json').write_text(json.dumps(dict(complete=True,epochs=60,updates=10200)))
    return tmp_path


def test_completed_dp_hashes_verified_without_mutation(completed_dp):
    before={p:p.read_bytes() for p in completed_dp.rglob('*') if p.is_file()}
    row=m.preserved_dp(completed_dp,verify_payload=True)
    assert set(row)==set('AB') and row['A']['updates']==row['B']['updates']==10200
    assert before=={p:p.read_bytes() for p in before}


@pytest.mark.parametrize('problem',['payload','epoch','updates','incomplete','validation_selection','symlink'])
def test_any_changed_dp_or_selection_rejected(completed_dp,problem):
    train=completed_dp/'learning/A/training'
    if problem=='payload':(train/'last.pt').write_bytes(b'changed')
    elif problem=='symlink':
        (train/'last.pt').unlink();(train/'last.pt').symlink_to(train/'best.pt')
    else:
        path=train/('finished.json' if problem=='incomplete' else 'deployment.json')
        value=json.loads(path.read_text())
        if problem=='epoch':value['epoch']=59
        elif problem=='updates':value['update']=10199
        elif problem=='incomplete':value['complete']=False
        else:value['validation_used_for_selection']=True
        path.write_text(json.dumps(value))
    with pytest.raises(ValueError):m.preserved_dp(completed_dp,verify_payload=True)


def test_prepare_refuses_existing_registry_without_overwrite(tmp_path,monkeypatch):
    job=tmp_path/'job.json';reg=tmp_path/'reg.json';reg.write_text('existing evidence')
    monkeypatch.setattr(m,'JOB',job);monkeypatch.setattr(m,'REGISTRATION',reg)
    with pytest.raises(ValueError):m.prepare()
    assert reg.read_text()=='existing evidence' and not job.exists()


def test_backend_project_maps_only_new_worker_entry(monkeypatch):
    from tools import tight_project
    entries=dict(tight_project.ENTRIES); called=[]
    monkeypatch.setattr(tight_project,'ENTRIES',entries)
    monkeypatch.setattr(tight_project,'main',lambda:called.append(list(sys.argv)))
    monkeypatch.setattr(sys,'argv',['python','project','train','--job',str(m.JOB)])
    m.project()
    assert entries['paired_backend_recovery07']==('train',m.WORKER_MODULE,['rear-pair'])
    assert 'paired_frontend' not in entries
    assert called==[['python','train','--job',str(m.JOB)]]


def test_backend_root_or_registry_substitution_rejected_without_gpu(tmp_path):
    with pytest.raises(ValueError):m.rear_pair(tmp_path,m.REGISTRATION)
    with pytest.raises(ValueError):m.rear_pair(m.ROOT/'learning',tmp_path/'other.json')


def test_amendment_whitelist_does_not_include_training_math():
    assert m.ALLOWED_AMENDMENT_PATHS==frozenset(('tools/tight_fresh_backend.py',
        'visuotactile/fresh_contracts.py','visuotactile/anchor_continue.py'))
    assert 'tools/tight_fresh_train.py' not in m.ALLOWED_AMENDMENT_PATHS


def test_historical_attempts_are_bound_as_preserved_receipts():
    paths=m.terminal_paths()
    assert m.HERE/'driver_main_recovery05/failure.json' in paths
    assert m.ROOT/'owners/main_train/project_exit.json' in paths
    assert m.HERE/'PAIRED_CONTRACT07_SOURCE_AMENDMENT.json' in paths
    assert m.HERE/'OLD_WATCHER06_CLOSED_FOR_RECOVERY07.json' in paths


def test_first_stage_failure_does_not_reach_evaluation(tmp_path,monkeypatch):
    root=tmp_path/'run';root.mkdir();(root/'session.json').write_text('{"deadline":9999999999}')
    out=tmp_path/'driver';owner=root/'owners/backend_recovery07';owner.parent.mkdir()
    monkeypatch.setattr(m,'ROOT',root);monkeypatch.setattr(m,'OUT',out);monkeypatch.setattr(m,'OWNER',owner)
    monkeypatch.setattr(m,'LOGS',root/'cycle_logs_recovery07')
    monkeypatch.setattr(m.original,'OUT',out)
    monkeypatch.setattr(m,'REGISTRATION',tmp_path/'registry.json');m.REGISTRATION.write_text('{}')
    monkeypatch.setattr(m,'validate_registration',lambda **kw:dict(source_sha256={'fixed':'source'}))
    calls=[]
    class Fixture(m.Driver):
        def run(self,name,args,gpu):
            calls.append(name);raise RuntimeError('fixture stage failure')
    with pytest.raises(RuntimeError,match='fixture stage failure'):Fixture().main()
    assert calls==['train_backend_recovery07']
    assert not (out/'closure.json').exists()
