import importlib.util
from pathlib import Path
import time
import pytest

P = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('archive06_tested', P/'leased_archive_shared06.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_only_pacing_changes_and_finite_stop_remains(tmp_path):
    c = m.Control(time.time()+60, tmp_path/'STOP')
    assert c.rate == 64 << 20
    c.check()
    c.stop.touch()
    with pytest.raises(TimeoutError): c.check()
    assert m.leased.archive.__module__ == 'leased_numeric_archive'


def test_external_presence_allowed_but_capacity_required():
    row = dict(ram_available_bytes=20*2**30, disk_free_bytes=20*2**30,
        io_full_avg10_percent=0., external_scan=dict(processes=[dict(pid=42)]))
    assert m.allowed(row)
    for key,value in [('ram_available_bytes',11*2**30), ('disk_free_bytes',11*2**30),
                      ('io_full_avg10_percent',5.1)]:
        assert not m.allowed(dict(row, **{key:value}))


def test_scan_errors_still_fail_closed(monkeypatch):
    monkeypatch.setattr(m, 'external_test_processes', lambda:dict(processes=[],errors=['unknown']))
    with pytest.raises(ValueError): m.observed()


def test_pressure_abort_preserves_failure_policy(tmp_path, monkeypatch):
    monkeypatch.setattr(m, 'LOG', tmp_path/'log')
    monkeypatch.setattr(m, 'observed', lambda:dict(ram_available_bytes=20*2**30,
        disk_free_bytes=20*2**30,io_full_avg10_percent=6))
    with pytest.raises(RuntimeError):m.checker_factory(None)()
