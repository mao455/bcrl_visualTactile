import sys
from pathlib import Path
from types import SimpleNamespace
import pytest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import shared_capacity06 as m
import run_main_shared06 as main


def sample(**extra):
    return dict(query_started_utc=99,utc=100,gpu_free_mib=20000,
        ram_available_bytes=50*2**30,disk_free_bytes=100*2**30,gpu_util_percent=100,**extra)


def test_actual_peak_plus_reserve():
    x=m.capacity_decision(sample(),gpu_resident_mib=14848,ram_resident_bytes=22*2**30,now=100)
    assert x['ready'] and x['required']['gpu_free_mib']==18944
    s=sample();s['gpu_free_mib']=18943
    assert m.capacity_decision(s,gpu_resident_mib=14848,now=100)['insufficient']==['gpu_free_mib']


@pytest.mark.parametrize('key,value',[('gpu_free_mib',float('nan')),('ram_available_bytes',True),('utc',80),('query_started_utc',70)])
def test_uncertain_capacity_rejected(key,value):
    s=sample();s[key]=value
    with pytest.raises(ValueError):m.capacity_decision(s,now=100)


def test_external_work_recorded_but_capacity_permits(monkeypatch):
    external=[dict(pid=123,vram_mib=500)]
    raw=dict(paused=True,reason='external_gpu_present',errors=[],external_gpu_processes=external,
        external_test_python_processes=[dict(pid=124)],raw_monitor_rows=[dict(raw='real')])
    monkeypatch.setattr(m,'ORIGINAL_INSPECT',lambda *a,**k:dict(raw))
    monkeypatch.setattr(m,'live_capacity',sample)
    monkeypatch.setattr(m.time,'time',lambda:100)
    out=m.inspect(m.ROOT,m.watch.DEFAULT_CONFIG)
    assert not out['paused'] and out['reason']=='shared_capacity_available'
    assert out['external_gpu_processes'] is external and out['raw_monitor_rows']==raw['raw_monitor_rows']


def test_native_telemetry_errors_still_pause(monkeypatch):
    raw=dict(errors=[dict(error='real error')],raw_monitor_rows=[{}])
    monkeypatch.setattr(m,'ORIGINAL_INSPECT',lambda *a,**k:dict(raw))
    monkeypatch.setattr(m,'live_capacity',sample)
    monkeypatch.setattr(m.time,'time',lambda:100)
    assert m.inspect(m.ROOT,m.watch.DEFAULT_CONFIG)['paused']


def test_exact_new_main_registration_and_scientific_stage_order():
    row=next(r for r in m.specs(m.ROOT,m.watch.DEFAULT_CONFIG) if r['name']=='main_train')
    assert row['module'].endswith('.parallel_rear_shared06')
    assert row['job'].name=='proposed_main_train_shared06.json'
    old=list(main.ORIGINAL_STAGES());new=list(main.shared_stages())
    assert [r[0] for r in old]==[r[0] for r in new]
    changed=[a[0] for a,b in zip(old,new) if a!=b]
    assert changed==['train_four_components_parallel_rears']


def test_startup_allows_external_and_requires_exact_watcher():
    row=dict(utc=100,pid=3,errors=[],schedule_conflicts=[],paused=False,reason='shared_capacity_available',
        active_resource_roots=[],raw_monitor_rows=[],registered_workers_excluded=[],
        external_gpu_processes=[dict(pid=8)],external_test_python_processes=[dict(pid=9)])
    proc=SimpleNamespace(pid=3,is_running=lambda:True,cmdline=lambda:['python','-m',m.MODULE,'--audit',str(m.AUDIT),'--apply'],
        cwd=lambda:str(m.watch.PROJECT),create_time=lambda:90)
    assert m.startup_row(row,proc,100)['external_presence_is_not_veto']
    proc.cmdline=lambda:['python','wrong.py']
    with pytest.raises(ValueError):m.startup_row(row,proc,100)
