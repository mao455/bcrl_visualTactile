from types import SimpleNamespace
import pytest
from outputs.diagnostics.tight_paired_dagger_20261122_01 import shared_capacity08 as m


def test_only_exact_missing_backend_owner_added():
    old = m.base.specs(m.ROOT,m.watch.DEFAULT_CONFIG)
    new = m.specs(m.ROOT,m.watch.DEFAULT_CONFIG)
    assert new[:-1] == old
    assert new[-1] == dict(name='backend_recovery08', owner=m.ROOT/'owners/backend_recovery08',
        module='outputs.diagnostics.tight_paired_dagger_20261122_01.parallel_rear_recovery08',
        operation='train',job=m.HERE/'proposed_backend_recovery08.json')
    assert m.inspect is m.base.inspect
    assert m.capacity_decision is m.base.capacity_decision


@pytest.mark.parametrize('gap',[False,True])
def test_new_exact_watcher_preserves_external_capacity_sharing(gap):
    row = dict(utc=100,pid=3,errors=[],schedule_conflicts=[],paused=gap,
        reason='no_fresh_owned_telemetry' if gap else 'shared_capacity_available',
        active_resource_roots=[],raw_monitor_rows=[],registered_workers_excluded=[],
        external_gpu_processes=[dict(pid=8)],external_test_python_processes=[dict(pid=9)])
    proc = SimpleNamespace(pid=3,is_running=lambda:True,
        cmdline=lambda:['python','-m',m.MODULE,'--audit',str(m.AUDIT),'--apply'],
        cwd=lambda:str(m.watch.PROJECT),create_time=lambda:90)
    assert m.startup_row(row,proc,100,allow_gap=True)['external_presence_is_not_veto']
    proc.cmdline=lambda:['python','-m',m.base.MODULE,'--audit',str(m.base.AUDIT),'--apply']
    with pytest.raises(ValueError):m.startup_row(row,proc,100,allow_gap=True)
