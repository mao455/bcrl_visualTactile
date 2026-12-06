"""CPU-only continuation identity, durability and launch fixtures."""
import json
from pathlib import Path
import sys
import pytest
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import run_backend_recovery10 as m


def test_exact_new_owner_job_and_watcher():
    import shared_capacity10 as watch
    spec=next(x for x in watch.specs(m.ROOT,m.CONFIG) if x['name']=='backend_recovery10')
    assert spec['owner']==m.OWNER and spec['module']==m.WORKER_MODULE and spec['job']==m.JOB
    assert m.backend_job()['resource_root']==str(m.OWNER)
    assert m.backend_job()['stages'][0]['entry']=='paired_backend_recovery10'


def test_remaining_stages_guard_and_no_frontend_or_collection():
    rows=list(m.stages());names=[r[0] for r in rows]
    assert names==['train_backend_recovery10','verify_final_actual_training','prepare_development',
        'evaluate_development','summarize_development','prepare_test','evaluate_test','summarize_test',
        'audit_collection_cuda_noise_recovery05']
    assert rows[1][1][-1]==str(m.HERE/'presealed_guard_main_recovery10.json')
    assert not any('frontend' in repr(r) or 'cache_own_observations' in repr(r) for r in rows)


def test_native_command_set_skips_both_completed_prepares_and_uses_exact_scoped_wrapper():
    commands=m.native_commands()
    assert set(commands)=={'A_cache','A_train','A_offline','B_cache','B_train','B_offline'}
    for key,argv in commands.items():
        wrapped=m.wrapped_command(key)
        assert wrapped[1:3]==['-m',m.WAIT_MODULE]
        assert wrapped[wrapped.index('--')+1:]==argv
        assert wrapped[wrapped.index('--receipt-dir')+1]==str(m.RUNTIME/('wait_'+key))


def test_scoped_configuration_targets_original_native_lease_roots():
    c=m.wait_configuration();assert c['original_deadline']==1795684571.2261844
    assert c['commands']['A_cache']['lease_roots']==[str(m.ROOT/'learning/A/backend')]
    assert c['commands']['B_train']['lease_roots']==[str(m.ROOT/'learning/B/backend')]
    assert 'A_prepare' not in c['commands'] and 'B_prepare' not in c['commands']
    assert all(x['telemetry_path']==str(m.OWNER/'shared_resources.json') for x in c['commands'].values())


@pytest.fixture
def cache(tmp_path):
    dest=tmp_path/'learning/A/backend/A/nominal';dest.mkdir(parents=True)
    (dest/'done.pt').write_bytes(b'complete nominal')
    index=dict(base_sha256='a'*64,episodes={'done':dict(sha256=m.original.digest(dest/'done.pt'),ticks=10,plans=1)})
    (dest/'index.json').write_text(json.dumps(index))
    return tmp_path,dest,index


def test_complete_cache_verifies_without_any_write_and_allows_added_entries(cache):
    root,dest,index=cache;before=(dest/'done.pt').read_bytes()
    r=m.cache_boundary(root,role='A',verify_payload=True,expected=index)
    new=dict(index,episodes=dict(index['episodes'],later=dict(sha256='b'*64)))
    (dest/'index.json').write_text(json.dumps(new))
    assert m.cache_boundary(root,role='A',verify_payload=True,expected=index)==r
    assert r['count']==1 and (dest/'done.pt').read_bytes()==before


@pytest.mark.parametrize('problem',['payload','index','missing','symlink'])
def test_cache_mutation_rejected(cache,problem):
    root,dest,index=cache
    if problem=='payload':(dest/'done.pt').write_bytes(b'bad')
    elif problem=='index':
        new=dict(index,episodes={'done':dict(index['episodes']['done'],ticks=11)})
        (dest/'index.json').write_text(json.dumps(new))
    else:
        (dest/'done.pt').unlink()
        if problem=='symlink':(dest/'done.pt').symlink_to(dest/'index.json')
    with pytest.raises(ValueError):m.cache_boundary(root,role='A',verify_payload=True,expected=index)


def test_preserves_exact174_plus16_prior_payloads_while_both_native_caches_extend(tmp_path):
    """Two prepared partial roots remain usable; no existing cache is rewritten."""
    old={};before={};snapshots={}
    for role,count in (('A',174),('B',16)):
        dest=tmp_path/'learning'/role/'backend'/role/'nominal';dest.mkdir(parents=True)
        rows={}
        for n in range(count):
            identity=f'family_{n:03d}';path=dest/(identity+'.pt');path.write_bytes(f'{role}{n}'.encode())
            rows[identity]=dict(sha256=m.original.digest(path),ticks=n+1)
            before[str(path)]=(path.read_bytes(),path.stat().st_ino,path.stat().st_mtime_ns)
        snapshots[role]=dict(base_sha256=role*64,episodes=rows)
        (dest/'index.json').write_text(json.dumps(snapshots[role]))
        old[role]=m.cache_boundary(tmp_path,role=role,verify_payload=True,expected=snapshots[role])
        added=dest/'new.pt';added.write_bytes(b'new cache')
        extended=dict(snapshots[role],episodes=dict(rows,new=dict(sha256=m.original.digest(added),ticks=10)))
        (dest/'index.json').write_text(json.dumps(extended))
    for role in 'AB':
        assert m.cache_boundary(tmp_path,role=role,verify_payload=True,expected=snapshots[role])==old[role]
    assert old['A']['count']==174 and old['B']['count']==16
    for name,identity in before.items():
        path=Path(name);assert (path.read_bytes(),path.stat().st_ino,path.stat().st_mtime_ns)==identity


def test_cache_header_mutation_is_rejected_even_when_old_payload_sha_matches(cache):
    root,dest,index=cache
    (dest/'index.json').write_text(json.dumps(dict(index,base_sha256='b'*64)))
    with pytest.raises(ValueError,match='contract/header'):
        m.cache_boundary(root,role='A',verify_payload=True,expected=index)


def prepared_fixture(tmp_path):
    for role in 'AB':
        learning=tmp_path/'learning'/role;training=learning/'training';training.mkdir(parents=True)
        (training/'deployment.json').write_text(json.dumps(dict(checkpoint_sha256=role*64)))
        rear=learning/'backend';(rear/role/'training').mkdir(parents=True)
        (rear/'prepared.json').write_text(json.dumps(dict(role=role,epochs=60,
            source_frontend_sha256=role*64,train=228+(role=='B')*3,validation=6)))
    return tmp_path


def test_both_prepares_are_accepted_and_never_repeated_before_rear_training(tmp_path):
    root=prepared_fixture(tmp_path)
    bound=m.prepared_backends(root,require_unstarted=True)
    assert bound['A']['train']==228 and bound['B']['train']==231
    checkpoint=root/'learning/B/backend/B/training/checkpoint.pt';checkpoint.write_bytes(b'started')
    with pytest.raises(ValueError,match='started rear trainer'):
        m.prepared_backends(root,require_unstarted=True)
    # Normal source validation after training still checks both prepare identities.
    assert m.prepared_backends(root)==bound


def test_mismatched_frontend_in_existing_prepare_rejected_before_any_worker(tmp_path):
    root=prepared_fixture(tmp_path);p=root/'learning/B/backend/prepared.json'
    row=json.loads(p.read_text());row['source_frontend_sha256']='other';p.write_text(json.dumps(row))
    with pytest.raises(ValueError,match='different DP'):
        m.prepared_backends(root,require_unstarted=True)


def test_atomic_telemetry_redirect_preserves_old_owner_and_receipt(tmp_path):
    old=tmp_path/'old';new=tmp_path/'new';old.write_text('07 unchanged');new.write_text('08')
    p=tmp_path/'shared.json';p.symlink_to(old);receipts=[]
    m.atomic_telemetry_transition(p,new,tmp_path/'receipt',lambda path,row:receipts.append(row),expected_old=str(old))
    assert p.is_symlink() and p.read_text()=='08' and old.read_text()=='07 unchanged'
    assert receipts[0]['old']==str(old) and receipts[0]['atomic'] is True
    assert not (tmp_path/'shared.json.recovery10_new').exists()


def test_unexpected_telemetry_target_rejected_before_mutation(tmp_path):
    p=tmp_path/'shared';p.symlink_to(tmp_path/'actual');calls=[]
    with pytest.raises(ValueError):m.atomic_telemetry_transition(p,tmp_path/'new',tmp_path/'r',lambda *x:calls.append(x),expected_old='other')
    assert str(p.readlink())==str(tmp_path/'actual') and not calls


def test_project_registers_only_new_entry(monkeypatch):
    from tools import tight_project
    entries={};called=[]
    monkeypatch.setattr(tight_project,'ENTRIES',entries);monkeypatch.setattr(tight_project,'main',lambda:called.append(list(sys.argv)))
    monkeypatch.setattr(sys,'argv',['python','project','train','--job',str(m.JOB)])
    m.project()
    assert entries=={'paired_backend_recovery10':('train',m.WORKER_MODULE,['rear-pair'])}
    assert called==[['python','train','--job',str(m.JOB)]]


def test_wrong_runtime_root_rejected_before_science(tmp_path):
    with pytest.raises(ValueError):m.rear_pair(tmp_path,m.REGISTRATION)
    with pytest.raises(ValueError):m.rear_pair(m.ROOT/'learning',tmp_path/'other')


def test_existing_preparation_identity_never_overwritten(tmp_path,monkeypatch):
    reg=tmp_path/'reg';job=tmp_path/'job';reg.write_text('old')
    monkeypatch.setattr(m,'REGISTRATION',reg);monkeypatch.setattr(m,'JOB',job)
    with pytest.raises(ValueError):m.prepare()
    assert reg.read_text()=='old' and not job.exists()


def test_launched_stage_failure_cannot_reach_evaluation(tmp_path,monkeypatch):
    root=tmp_path/'run';root.mkdir();(root/'session.json').write_text('{"deadline":9999999999}')
    out=tmp_path/'driver';owner=root/'owners/backend_recovery10';owner.parent.mkdir()
    monkeypatch.setattr(m,'ROOT',root);monkeypatch.setattr(m,'OUT',out);monkeypatch.setattr(m,'OWNER',owner)
    monkeypatch.setattr(m,'LOGS',root/'cycle_logs_recovery10')
    monkeypatch.setattr(m.original,'ROOT',root);monkeypatch.setattr(m.original,'OUT',out)
    monkeypatch.setattr(m,'REGISTRATION',tmp_path/'registry');m.REGISTRATION.write_text('{}')
    monkeypatch.setattr(m,'validate_registration',lambda **kw:dict(source_sha256={'fixed':'source'}))
    calls=[]
    class Fixture(m.Driver):
        def run(self,name,args,gpu):calls.append(name);raise RuntimeError('fixture stage failure')
    with pytest.raises(RuntimeError,match='fixture stage failure'):Fixture().main()
    assert calls==['train_backend_recovery10'] and not (out/'closure.json').exists()
