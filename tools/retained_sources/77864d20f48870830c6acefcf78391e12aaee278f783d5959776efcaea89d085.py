import importlib.util
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import pytest

p=Path(__file__).resolve().with_name('final_compute_shared06.py')
s=importlib.util.spec_from_file_location('compute06',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)


def test_overlapping_intervals_do_not_double_count():
    result=m.union([[5,9],[1,7],[10,12],[12,13],[2,3]])
    assert result==dict(intervals=[[1,9],[10,13]],seconds=11)


@pytest.mark.parametrize('interval',[[2,1],[False,3],[0,float('nan')]])
def test_invalid_intervals_rejected(interval):
    with pytest.raises(ValueError):m.union([interval])


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


@pytest.fixture
def completed_inventory(tmp_path, monkeypatch):
    """All inventory input is synthetic metadata under this test's tmp_path."""
    here, root = tmp_path/'metadata', tmp_path/'run'
    monkeypatch.setattr(m, 'HERE', here)
    monkeypatch.setattr(m, 'ROOT', root)
    monkeypatch.setattr(m, 'time', SimpleNamespace(time=lambda: 500.0))
    write_json(here/'driver_main_recovery05/status.json', {'stage': 'main_stages_complete'})
    write_json(here/'wait_main_shared06/status.json', {'stage': 'reviewed_main_closed'})
    write_json(here/'watch_shared_capacity06/resource_watch_v4_exit.json',
               {'modified_schedules': 0, 'conflicts': []})
    write_json(root/'session.json', {'started_utc': 0, 'deadline': 1000})
    components = {}
    for phase, directory in [('parents', 'common180_parents'), ('new', 'learning')]:
        for role in 'AB':
            for component, sub in [('DP', 'training'), ('Transformer', f'backend/{role}/training')]:
                directory_path = root/directory/role/sub
                updates = (7200 if component == 'DP' else 22763) if phase == 'parents' else {
                    ('A', 'DP'): 120, ('B', 'DP'): 130,
                    ('A', 'Transformer'): 240, ('B', 'Transformer'): 250,
                }[role, component]
                write_json(directory_path/'deployment.json', {'epoch': 60, 'update': updates})
                finished = {'updates': updates, 'wall_seconds': 2}
                finished.update({'complete': True} if component == 'DP' else
                                {'target_reached': True, 'control_tick_epochs': 60})
                write_json(directory_path/'finished.json', finished)
                components[phase, role, component] = directory_path
    owners = {
        'main_cache': (root/'owners/main_cache', 100, 200),
        'main_train': (root/'owners/main_train', 190, 300),
        'development': (root/'evaluation/development', 300, 360),
        'test': (root/'evaluation/test', 350, 420),
    }
    for directory_path, start, end in owners.values():
        write_json(directory_path/'project_job_started.json', {'utc': start})
        write_json(directory_path/'project_exit.json', {'utc': end, 'children_reaped': True})
    for stage, start, end in [('summarize_development', 355, 365),
                              ('summarize_test', 410, 430),
                              ('audit_collection_cuda_noise_recovery05', 90, 110)]:
        write_json(here/'driver_main_recovery05'/(stage+'_shared_capacity06_admission.json'),
                   {'utc': start})
        write_json(root/'cycle_logs'/(stage+'_exit.json'), {'utc': end, 'returncode': 0})
    write_json(root/'collection/collection_summary.json', {'synthetic_collection': True})
    write_json(root/'evaluation/test/summary/primary_summary.json', {'synthetic_test': True})
    return SimpleNamespace(here=here, root=root, components=components, owners=owners)


def test_complete_inventory_counts_eight_components_and_closed_union(completed_inventory):
    result = m.inventory()
    assert len(result['components']) == 8
    assert result['committed_parent_updates'] == 59926
    assert result['committed_main_updates'] == 740
    assert result['discarded_parent_update_count'] == 0
    assert len(result['owners']) == 4
    assert all(owner['closure_status'] == 'closed' and owner['wall_time_certified']
               and owner['children_reaped'] is True for owner in result['owners'])
    assert result['owner_and_standalone_interval_union'] == {
        'intervals': [[90, 430]], 'seconds': 340}
    assert result['cutoff_utc'] == 500.0
    assert result['gpu_hours'] is None
    assert str(completed_inventory.components['parents', 'A', 'DP']/'deployment.json') in result['source_small_metadata_sha256']


def test_original_collection_missing_exit_is_unknown_and_excluded(completed_inventory):
    directory_path = completed_inventory.root/'owners/collection'
    write_json(directory_path/'project_job_started.json', {'utc': 10})
    write_json(directory_path/'project_failure.json', {'reason': 'historical process loss'})
    result = m.inventory()
    owner = next(owner for owner in result['owners'] if owner['path'] == str(directory_path))
    assert owner['start_utc'] == 10
    assert owner['end_utc'] is None
    assert owner['elapsed_s'] is None
    assert owner['children_reaped'] is None
    assert owner['closure_status'] == 'historical_exit_missing'
    assert owner['wall_time_certified'] is False
    assert owner['exit_receipt'] is None
    assert 'unknown' in owner['limitation'] and 'excluded' in owner['limitation']
    assert owner['failure'] == {'reason': 'historical process loss'}
    assert result['owner_and_standalone_interval_union'] == {
        'intervals': [[90, 430]], 'seconds': 340}
    assert str(directory_path/'project_job_started.json') in result['source_small_metadata_sha256']
    assert str(directory_path/'project_exit.json') not in result['source_small_metadata_sha256']


def test_original_collection_with_valid_exit_counts_normally(completed_inventory):
    directory_path = completed_inventory.root/'owners/collection'
    write_json(directory_path/'project_job_started.json', {'utc': 10})
    write_json(directory_path/'project_exit.json', {'utc': 50, 'children_reaped': True})
    result = m.inventory()
    owner = next(owner for owner in result['owners'] if owner['path'] == str(directory_path))
    assert owner['end_utc'] == 50 and owner['elapsed_s'] == 40
    assert owner['closure_status'] == 'closed' and owner['wall_time_certified'] is True
    assert result['owner_and_standalone_interval_union'] == {
        'intervals': [[10, 50], [90, 430]], 'seconds': 380}


def test_original_collection_null_exit_is_invalid_not_missing(completed_inventory):
    directory_path = completed_inventory.root/'owners/collection'
    write_json(directory_path/'project_job_started.json', {'utc': 10})
    write_json(directory_path/'project_exit.json', None)
    with pytest.raises(ValueError, match='Invalid owner exit receipt'):
        m.inventory()


def test_original_collection_unreaped_exit_is_rejected(completed_inventory):
    directory_path = completed_inventory.root/'owners/collection'
    write_json(directory_path/'project_job_started.json', {'utc': 10})
    write_json(directory_path/'project_exit.json', {'utc': 50, 'children_reaped': False})
    with pytest.raises(ValueError, match='Unreaped owner'):
        m.inventory()


@pytest.mark.parametrize('owner_name', ['main_cache', 'main_train', 'development', 'test'])
@pytest.mark.parametrize('receipt', ['project_job_started.json', 'project_exit.json'])
def test_current_owner_missing_receipt_rejected(completed_inventory, owner_name, receipt):
    directory_path = completed_inventory.owners[owner_name][0]
    (directory_path/receipt).unlink()
    with pytest.raises(ValueError, match='(start|exit) receipt missing'):
        m.inventory()


@pytest.mark.parametrize('owner_name', ['main_cache', 'main_train', 'development', 'test'])
def test_current_owner_missing_both_receipts_rejected(completed_inventory, owner_name):
    directory_path = completed_inventory.owners[owner_name][0]
    (directory_path/'project_job_started.json').unlink()
    (directory_path/'project_exit.json').unlink()
    with pytest.raises(ValueError, match='start receipt missing'):
        m.inventory()


@pytest.mark.parametrize('owner_name', ['main_cache', 'main_train', 'development', 'test'])
def test_current_owner_missing_directory_rejected(completed_inventory, owner_name):
    shutil.rmtree(completed_inventory.owners[owner_name][0])
    with pytest.raises(ValueError, match='start receipt missing'):
        m.inventory()


@pytest.mark.parametrize('owner_name', ['main_cache', 'main_train', 'development', 'test'])
@pytest.mark.parametrize('reaped', [False, None, 1])
def test_current_owner_unreaped_exit_rejected(completed_inventory, owner_name, reaped):
    directory_path, _, end = completed_inventory.owners[owner_name]
    write_json(directory_path/'project_exit.json', {'utc': end, 'children_reaped': reaped})
    with pytest.raises(ValueError, match='Unreaped owner'):
        m.inventory()


def test_other_historical_owner_missing_exit_rejected(completed_inventory):
    write_json(completed_inventory.root/'owners/collection_recovery/project_job_started.json', {'utc': 10})
    with pytest.raises(ValueError, match='exit receipt missing'):
        m.inventory()


@pytest.mark.parametrize('invalid_start', [False, float('nan'), '10'])
def test_historical_unknown_exit_still_requires_valid_start(completed_inventory, invalid_start):
    write_json(completed_inventory.root/'owners/collection/project_job_started.json',
               {'utc': invalid_start})
    with pytest.raises(ValueError, match='Invalid recorded interval'):
        m.inventory()


@pytest.mark.parametrize('component', ['DP', 'Transformer'])
def test_component_deployment_update_mismatch_rejected(completed_inventory, component):
    directory_path = completed_inventory.components['new', 'A', component]
    write_json(directory_path/'deployment.json', {'epoch': 60, 'update': 999})
    with pytest.raises(ValueError, match='committed update counts differ or are invalid'):
        m.inventory()


@pytest.mark.parametrize('component', ['DP', 'Transformer'])
@pytest.mark.parametrize('receipt, field', [('finished.json', 'updates'), ('deployment.json', 'update')])
@pytest.mark.parametrize('invalid', [-1, True, 1.5, '120', None])
def test_component_invalid_update_counts_rejected(completed_inventory, component, receipt, field, invalid):
    path = completed_inventory.components['new', 'A', component]/receipt
    payload = json.loads(path.read_text())
    payload[field] = invalid
    write_json(path, payload)
    with pytest.raises(ValueError, match='committed update counts differ or are invalid'):
        m.inventory()


def test_zero_committed_updates_are_valid_nonnegative_integers(completed_inventory):
    directory_path = completed_inventory.components['new', 'A', 'DP']
    write_json(directory_path/'deployment.json', {'epoch': 60, 'update': 0})
    write_json(directory_path/'finished.json', {'complete': True, 'updates': 0})
    result = m.inventory()
    assert result['committed_main_updates'] == 620


def test_discarded_updates_and_cpu_archives_stay_separate(completed_inventory):
    write_json(completed_inventory.root/'common180_parents/A/training/recovery.fixture.json',
               {'known_discarded_update_ids': [6841, 6842, 6843, 6844]})
    for name, saved in [('leased_archive_capacity01', [13, 17]),
                        ('leased_archive_shared07', [19])]:
        directory_path = completed_inventory.here/name
        write_json(directory_path/'registration.json', {'utc': 1, 'binding': 'synthetic archive'})
        write_json(directory_path/'complete.json', {'utc': 80})
        for index, saved_bytes in enumerate(saved):
            write_json(directory_path/f'file_{index}.json', {'saved_bytes': saved_bytes})
    result = m.inventory()
    assert result['committed_parent_updates'] == 59926
    assert result['committed_main_updates'] == 740
    assert result['discarded_parent_update_count'] == 4
    assert result['discarded_parent_updates'][0]['age_and_exposure_credit'] == 0
    assert len(result['cold_archives']) == 2
    assert sum(archive['completed_files'] for archive in result['cold_archives']) == 3
    assert sum(archive['saved_bytes'] for archive in result['cold_archives']) == 49
    assert result['owner_and_standalone_interval_union']['seconds'] == 340
