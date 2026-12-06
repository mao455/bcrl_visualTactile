"""CPU fixtures only: no trainer, service, GPU query, or process is launched."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from outputs.diagnostics.tight_paired_dagger_20261122_01 import parallel_rear_shared06 as p


def registration():
    return dict(max_telemetry_age_s=3., min_ram_bytes=10*2**30,
        ram_per_worker_bytes=6*2**30, vram_per_worker_mib=1536,
        min_gpu_free_mib=4096, safety_factor=1.25)


def telemetry():
    external = dict(pid=7, vram_mib=2048, owned=False)
    return dict(utc_epoch=100., gpu_processes=[external], external_gpu_processes=[external],
        process_telemetry_errors=[], ram_available_bytes=32*2**30, gpu_free_mib=20000)


def scan():
    return dict(processes=[dict(pid=8, cwd='/external/project')], errors=[])


def test_external_presence_allowed_with_original_row_and_bounds():
    row, reg = telemetry(), registration()
    saved = deepcopy(row)
    original = p.base.admission(row, reg, 100., 2)
    assert original['reasons'] == ['external_gpu_present']
    result = p.admission(row, reg, 100., 2)
    assert result['allowed'] and result['reasons'] == []
    assert result['external_gpu_processes'] == saved['external_gpu_processes']
    assert row == saved
    assert p.readiness(row, scan(), reg, 100.)['allowed']


def test_actual_remaining_capacity_selects_serial():
    row = telemetry()
    row['ram_available_bytes'] = 20*2**30
    assert not p.admission(row, registration(), 100., 2)['allowed']
    assert p.admission(row, registration(), 100., 1)['allowed']
    row['gpu_free_mib'] = 5000
    assert not p.admission(row, registration(), 100., 1)['allowed']


@pytest.mark.parametrize('field,value', [('utc_epoch', 95.), ('gpu_free_mib', 4000),
    ('ram_available_bytes', 9*2**30), ('process_telemetry_errors', ['read failed']),
    ('gpu_processes', None), ('external_gpu_processes', None),
    ('gpu_free_mib', float('nan')), ('gpu_free_mib', float('inf')),
    ('gpu_free_mib', True), ('ram_available_bytes', -1)])
def test_capacity_or_telemetry_errors_remain_vetoes(field, value):
    row = telemetry()
    row[field] = value
    assert not p.admission(row, registration(), 100., 2)['allowed']
    assert not p.readiness(row, scan(), registration(), 100.)['allowed']


@pytest.mark.parametrize('external_scan', [None, {}, dict(processes=[], errors=['denied']),
    dict(processes=None, errors=[])])
def test_scan_errors_fail_closed(external_scan):
    assert not p.readiness(telemetry(), external_scan, registration(), 100.)['allowed']


@pytest.mark.parametrize('workers', [0, 3, True, 1.5])
def test_invalid_worker_count_fails_closed(workers):
    assert not p.admission(telemetry(), registration(), 100., workers)['allowed']


def test_job_preserves_original_stages_and_owner_changes_registration_only():
    old = p.base.proposed_job()
    expected = deepcopy(old)
    expected['stages'][-1]['args'][-1] = str(p.REGISTRATION)
    assert p.proposed_job() == expected
    assert p.proposed_job()['resource_root'] == old['resource_root']
    for role in 'AB':
        assert p.base.stage_commands(p.ROOT/'learning', role)[2][2:5] == [
            'tools.tight_paired_learning', 'rear-train', '--root']


def test_registration_keeps_all_source_data_schedule_and_capacity_fields():
    old = p.base.read(p.base.REGISTRATION)
    new = p.expected_registration()
    for key in ('root', 'owner', 'serial_job', 'expected_serial_job', 'deadline',
                'epochs', 'deploy_epoch', 'cpu_affinity', 'threads', 'ram_per_worker_bytes',
                'vram_per_worker_mib', 'min_ram_bytes', 'min_gpu_free_mib',
                'max_telemetry_age_s', 'safety_factor'):
        assert new[key] == old[key]
    for path, digest in old['source_sha256'].items():
        assert new['source_sha256'][path] == digest
    assert new['wrapper_sha256'] == p.base.digest(p.__file__)
    assert new['external_presence_is_veto'] is False
    assert p.RUNTIME != p.HERE/'parallel_rear_runtime'


def test_changed_frozen_source_rejected(monkeypatch):
    actual = p.base.digest
    monkeypatch.setattr(p.base, 'digest', lambda path:'changed' if str(path)==p.base.__file__ else actual(path))
    with pytest.raises(ValueError, match='Frozen rear proposal'):
        p.expected_registration()


def test_prepare_never_overwrites(tmp_path, monkeypatch):
    job, reg = tmp_path/'job.json', tmp_path/'registration.json'
    job.write_text('original')
    monkeypatch.setattr(p, 'JOB', job)
    monkeypatch.setattr(p, 'REGISTRATION', reg)
    monkeypatch.setattr(p, 'expected_registration', lambda:{})
    with pytest.raises(ValueError, match='Preserve existing'):
        p.prepare()
    assert job.read_text() == 'original' and not reg.exists()


def fake_run_environment(tmp_path, monkeypatch, *, available_ram=32*2**30):
    root = tmp_path/'learning'
    root.mkdir()
    runtime = tmp_path/'runtime'
    reg = dict(registration(), root=str(root), owner=str(tmp_path/'owner'),
               cpu_affinity=[8], deadline=1000., cache_and_offline_vram_per_worker_mib=1024)
    reg_path = tmp_path/'registration.json'
    reg_path.write_text('{}')
    monkeypatch.setattr(p, 'REGISTRATION', reg_path)
    row = telemetry()
    row.update(utc_epoch=100., ram_available_bytes=available_ram)
    monkeypatch.setattr(p, 'validate', lambda *_:reg)
    monkeypatch.setattr(p, 'RUNTIME', runtime)
    monkeypatch.setattr(p.time, 'time', lambda:100.)
    monkeypatch.setattr(p.os, 'sched_getaffinity', lambda _: {8})
    monkeypatch.setattr(p.os, 'sched_setaffinity', lambda *_:None)
    from outputs.diagnostics.tight_paired_dagger_20261122_01 import resource_watch_v4 as w
    monkeypatch.setattr(w, 'external_test_processes', scan)
    actual_read = p.base.read
    monkeypatch.setattr(p.base, 'read', lambda path: deepcopy(row) if Path(path).name=='shared_resources.json'
        else dict(deadline=1000.) if Path(path).name=='session.json' else actual_read(path))
    calls = []
    def run_roles(commands, parallel, deadline, stops, ready, output):
        assert ready() is True
        assert deadline == 1000.
        calls.append(dict(commands=commands, parallel=parallel, stops=stops, output=output))
        if Path(output).name == 'serial_caches':
            for role in 'AB':
                cache = root/role/'backend'/role/'nominal'
                cache.mkdir(parents=True)
                (cache/'record.pt').write_bytes(b'x')
        return [dict(returncode=0)]
    monkeypatch.setattr(p.base, 'run_roles', run_roles)
    return root, runtime, calls, reg


@pytest.mark.parametrize('available_ram,parallel', [(32*2**30, True), (20*2**30, False)])
def test_run_delegates_identical_commands_and_capacity_choice(tmp_path, monkeypatch, available_ram, parallel):
    root, runtime, calls, _ = fake_run_environment(tmp_path, monkeypatch, available_ram=available_ram)
    p.run(root, p.REGISTRATION)
    assert [call['parallel'] for call in calls] == [False, parallel, False]
    assert all(tmp_path/'STOP_CYCLE' in call['stops'] for call in calls)
    for role in 'AB':
        commands = p.base.stage_commands(root, role)
        assert calls[0]['commands'][role] == commands[:2]
        assert calls[1]['commands'][role] == [commands[2]]
        assert calls[2]['commands'][role] == [commands[3]]
    decision = json.loads((runtime/'admission.json').read_text())
    assert decision['parallel'] is parallel
    assert decision['raw_monitor_row']['external_gpu_processes'] == telemetry()['external_gpu_processes']
    assert decision['actual_nominal_cache_bytes'] == dict(A=1, B=1)
    assert decision['admission_registration']['ram_per_worker_bytes'] == 6*2**30
    assert (runtime/'complete.json').exists()
    readiness_rows = [json.loads(line)['decision'] for line in (runtime/'readiness.jsonl').read_text().splitlines()]
    assert {r['launch_registration']['vram_per_worker_mib'] for r in readiness_rows} == {1024, 1536}
    assert all(r['raw_monitor_row']['external_gpu_processes'] for r in readiness_rows)


def test_launched_failure_is_terminal_and_original_error_propagates(tmp_path, monkeypatch):
    root, runtime, calls, _ = fake_run_environment(tmp_path, monkeypatch)
    original = p.base.run_roles
    def fail_training(*args):
        if Path(args[-1]).name == 'rear_training':
            raise RuntimeError('native child failed; no retry')
        return original(*args)
    monkeypatch.setattr(p.base, 'run_roles', fail_training)
    with pytest.raises(RuntimeError, match='no retry'):
        p.run(root, p.REGISTRATION)
    assert not (runtime/'serial_offline').exists()
    assert not (runtime/'complete.json').exists()


@pytest.mark.parametrize('stop_name', ['STOP_CYCLE', 'STOP'])
def test_deadline_stop_before_preparation_never_creates_runtime(tmp_path, monkeypatch, stop_name):
    root, runtime, calls, _ = fake_run_environment(tmp_path, monkeypatch)
    (tmp_path/stop_name).touch()
    with pytest.raises(TimeoutError, match='Original deadline or owned STOP'):
        p.run(root, p.REGISTRATION)
    assert not runtime.exists() and not calls


def test_expired_deadline_never_creates_runtime(tmp_path, monkeypatch):
    root, runtime, calls, _ = fake_run_environment(tmp_path, monkeypatch)
    monkeypatch.setattr(p.time, 'time', lambda:1001.)
    with pytest.raises(TimeoutError):
        p.run(root, p.REGISTRATION)
    assert not runtime.exists() and not calls


def test_preserve_existing_runtime(tmp_path, monkeypatch):
    root, runtime, calls, _ = fake_run_environment(tmp_path, monkeypatch)
    runtime.mkdir()
    with pytest.raises(FileExistsError):
        p.run(root, p.REGISTRATION)
    assert not calls


def test_delayed_child_launch_checks_peak_plus_reserve_again(tmp_path, monkeypatch):
    root, runtime, calls, _ = fake_run_environment(tmp_path, monkeypatch)
    original_read = p.base.read
    reads = [0]
    def falling_capacity(path):
        row = original_read(path)
        if Path(path).name == 'shared_resources.json':
            reads[0] += 1
            if reads[0] > 1:
                row['gpu_free_mib'] = 5000  # reserve passes, cache peak-plus-reserve fails
        return row
    monkeypatch.setattr(p.base, 'read', falling_capacity)
    with pytest.raises(AssertionError):
        p.run(root, p.REGISTRATION)  # mocked pipeline asserts its launch is admitted
    rows = [json.loads(line)['decision'] for line in (runtime/'readiness.jsonl').read_text().splitlines()]
    assert rows[0]['allowed'] is True
    assert rows[-1]['allowed'] is False
    assert rows[-1]['launch_capacity']['reasons'] == ['combined_vram_headroom']
    assert not (runtime/'complete.json').exists()
