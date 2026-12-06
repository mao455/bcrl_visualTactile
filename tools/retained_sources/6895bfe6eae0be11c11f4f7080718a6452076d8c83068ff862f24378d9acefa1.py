"""CPU-only temporary fixtures for inactive14; no actual lifecycle/payloads."""
import json,hashlib,os,time
from pathlib import Path
import pytest
from outputs.diagnostics.tight_paired_dagger_20261122_01 import run_test_admission14 as m
from outputs.diagnostics.tight_paired_dagger_20261122_01 import shared_capacity14 as w


def put(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))


@pytest.fixture
def env(tmp_path,monkeypatch):
    root=tmp_path/'run';here=tmp_path/'audit';here.mkdir();owner=root/'owners/test_fragment13';(owner/'dispatches').mkdir(parents=True)
    test=root/'evaluation/test';test.mkdir(parents=True)
    for name,value in dict(ROOT=root,HERE=here,OWNER=owner,TEST=test,JOB=here/'job13.json',REGISTRY=here/'reg14.json',REVIEW=here/'review14.json',BOUNDARY=here/'boundary14.json',OUT=here/'driver14',LOGS=root/'logs14',WATCH_AUDIT=here/'watch14',SCHEDULE_LOCK=root/'schedule14.lock').items():
        monkeypatch.setattr(m,name,value)
    monkeypatch.setattr(w,'AUDIT',m.WATCH_AUDIT)
    value13=dict(eligible_indices=[13,14],original_wave_session_sha256={})
    hashes={}
    for i in [13,14]:
        wave=test/f'wave{i:02d}';wave.mkdir();put(wave/'plan.json',dict(resource_root=str(test),pairs={}))
        put(wave/'session.json',dict(deadline=m.DEADLINE));hashes[str(wave)]=m.digest(wave/'plan.json')
        value13['original_wave_session_sha256'][str(wave/'session.json')]=m.digest(wave/'session.json')
    put(test/'registration.json',dict(wave_plan_sha256=hashes))
    reg13=here/'reg13.json';put(reg13,value13);monkeypatch.setattr(m.f,'REGISTRY',reg13)
    put(m.REGISTRY,dict(fake14=True));put(m.JOB,dict(fake_job13=True))
    return value13


def test_zero_native_attempts_accepts_only_original_base(env):
    assert m.zero_native_attempts(env)['native_attempts']==0


@pytest.mark.parametrize('file',['project_job_started.json','project_status.json','project_failure.json','project_stage_00.log',
                               'project_owner.lock','project_monitor.log','monitor.json','shared_resources.json','STOP','STOP_MONITOR'])
def test_native_owner_any_attempt_refuses(env,file):
    (m.OWNER/file).touch()
    with pytest.raises(ValueError):m.zero_native_attempts(env)


def test_native_fence_refuses(env):
    (m.OWNER/'dispatches/wave13.json').touch()
    with pytest.raises(ValueError,match='dispatch already'):m.zero_native_attempts(env)


@pytest.mark.parametrize('entry',['run_started.json','boot.log','unknown.json','concurrency.json'])
def test_pre_registration_any_extra_refuses(env,entry):
    (m.TEST/'wave13'/entry).touch()
    with pytest.raises(ValueError):m.zero_native_attempts(env)


def test_empty_directory_and_symlink_refuse(env):
    wave=m.TEST/'wave13';(wave/'empty').mkdir()
    with pytest.raises(ValueError):m.pristine_names(wave,allow_cooperative=True)
    (wave/'empty').rmdir();(wave/'concurrency.json').symlink_to(wave/'plan.json')
    with pytest.raises(ValueError):m.pristine_names(wave,allow_cooperative=True)


class FakeProcess:
    pid=123
    def is_running(self):return True
    def cmdline(self):return ['python','-m',w.MODULE,'--audit',str(w.AUDIT),'--apply']
    def cwd(self):return str(w.watch.PROJECT)
    def create_time(self):return time.time()-2


def pause_fixture(env,monkeypatch):
    import psutil
    monkeypatch.setattr(psutil,'Process',lambda pid:FakeProcess())
    audit=m.WATCH_AUDIT;audit.mkdir()
    state=dict(utc=time.time(),pid=123,errors=[],schedule_conflicts=[],paused=True,reason='no_fresh_owned_telemetry',
               active_resource_roots=[],raw_monitor_rows=[],registered_workers_excluded=[])
    put(audit/'resource_watch_v4_status.json',state)
    backup=audit/'resource_watch_v4_backups_1_123';backup.mkdir()
    path=m.TEST/'wave13/concurrency.json';path.write_bytes(m.paused_schedule_bytes(None,123))
    receipt=backup/(hashlib.sha256(str(path).encode()).hexdigest()+'.json')
    put(receipt,dict(path=str(path),existed=False,base64=None,sha256=None))
    return path,receipt,state


def test_exact_live_watcher_metadata_is_accepted(env,monkeypatch):
    path,receipt,state=pause_fixture(env,monkeypatch)
    with m.schedule_lock():row=m.guarded_wave(m.TEST/'wave13',{})
    assert row['watcher_pid']==123 and row['backup_sha256']==m.digest(receipt)


def test_cooperative_metadata_keeps_native_wait_when_capacity_paused(env,monkeypatch):
    path,receipt,state=pause_fixture(env,monkeypatch)
    state.update(reason='remaining_capacity_below_reserve')
    put(m.WATCH_AUDIT/'resource_watch_v4_status.json',state)
    assert m.verify_live_cooperative_schedule(path)['watcher_pid']==123


@pytest.mark.parametrize('mode',['wrong_pid','extra_key','changed_group','unknown_original','stale','conflict','wrong_backup'])
def test_unknown_or_stale_schedule_is_rejected(env,monkeypatch,mode):
    path,receipt,state=pause_fixture(env,monkeypatch)
    data=m.read(path)
    if mode=='wrong_pid':data['paired_resource_watch_v4_pid']=124;put(path,data)
    elif mode=='extra_key':data['unknown']=1;put(path,data)
    elif mode=='changed_group':data['pause_groups']=[None];put(path,data)
    elif mode=='unknown_original':put(receipt,dict(path=str(path),existed=True,base64='e30=',sha256=hashlib.sha256(b'{}').hexdigest()))
    elif mode=='stale':state['utc']-=20;put(m.WATCH_AUDIT/'resource_watch_v4_status.json',state)
    elif mode=='conflict':state['schedule_conflicts']=[str(path)];put(m.WATCH_AUDIT/'resource_watch_v4_status.json',state)
    elif mode=='wrong_backup':put(receipt,dict(path='/other',existed=False,base64=None,sha256=None))
    with pytest.raises(ValueError):m.verify_live_cooperative_schedule(path)


def test_guard_rejects_runtime_file_even_with_valid_schedule(env,monkeypatch):
    pause_fixture(env,monkeypatch);(m.TEST/'wave13/run_started.json').touch()
    with pytest.raises(ValueError):m.guarded_wave(m.TEST/'wave13',{})


def test_single_fence_and_amendment_identity(env,monkeypatch):
    pause_fixture(env,monkeypatch)
    monkeypatch.setattr(m,'validate',lambda:({},env))
    m.dispatch_fence(m.TEST/'wave13',env)
    fence=m.read(m.OWNER/'dispatches/wave13.json')
    assert fence['registration_sha256']==m.digest(m.f.REGISTRY)
    assert fence['admission14_registration_sha256']==m.digest(m.REGISTRY)
    assert fence['cooperative_metadata']['watcher_pid']==123
    with pytest.raises(FileExistsError):m.dispatch_fence(m.TEST/'wave13',env)


def test_native_worker_delegation_restores_adapter(env,monkeypatch):
    monkeypatch.setattr(m,'validate',lambda:({},env));calls=[]
    original=m.f.dispatch_fence
    def native(out):
        calls.append((out,m.f.dispatch_fence))
        raise RuntimeError('body failure is not retried')
    monkeypatch.setattr(m.f,'worker',native)
    with pytest.raises(RuntimeError,match='not retried'):m.worker(m.TEST/'wave13')
    assert len(calls)==1 and calls[0][1] is m.dispatch_fence and m.f.dispatch_fence is original


def test_same_native_job_single_worker_token(env,monkeypatch):
    from tools import tight_project
    monkeypatch.setitem(tight_project.ENTRIES,'paired_evaluate_fragment13',('evaluate',m.MODULE,[]))
    job=dict(version='tight_project_job_v1',operation='evaluate',stages=[dict(entry='paired_evaluate_fragment13',args=['worker','--output',str(m.TEST/'wave13')])])
    command=tight_project.commands(job,'evaluate')[0]
    assert command[1:]==['-m',m.MODULE,'worker','--output',str(m.TEST/'wave13')]
    assert command.count('worker')==1


def test_admission_amendment_only_residence():
    assert m.ADMISSION['ram_resident_bytes']==12*2**30
    assert m.ADMISSION['ram_reserve_bytes']==10*2**30
    assert m.ADMISSION['gpu_resident_mib']==11264 and m.ADMISSION['gpu_reserve_mib']==4096
    assert m.ADMISSION['cooperative_early_ram_margin_bytes']==2*2**30


def boundary_fixture(env,monkeypatch):
    import psutil
    def absent(pid):raise psutil.NoSuchProcess(pid)
    monkeypatch.setattr(psutil,'Process',absent)
    values={m.HERE/'driver_test_fragment13/failure.json':dict(error='helper failed'),
            m.HERE/'driver_test_fragment13/driver_exit.json':dict(pid=66,returned_after_owned_helpers=True),
            m.ROOT/'cycle_logs_fragment13/evaluate_fragment13.log':dict(fake_log=True),
            m.ROOT/'cycle_logs_fragment13/evaluate_fragment13_exit.json':dict(returncode=1),
            m.HERE/'WATCHER13_ACTUAL_CLOSED.json':dict(pid=77,source_pid_reaped=True,conflicts=[],
                service=dict(MainPID='0',ActiveState='inactive',Result='success'))}
    for path,value in values.items():put(path,value)
    certificate=dict(status='actual_fragment13_failed_before_native_owner',deadline=m.DEADLINE,
         original13_driver_reaped=True,no_external_signals=True,
         closed_identities=[dict(pid=66,created=1),dict(pid=77,created=2)],
         artifact_sha256={str(path):m.digest(path) for path in values})
    put(m.BOUNDARY,certificate)
    return certificate


def test_root_real_boundary_schema_accepts_only_closed_zero_attempt(env,monkeypatch):
    boundary_fixture(env,monkeypatch)
    assert m.boundary_gate(env)[1]['native_attempts']==0


def test_boundary_requires_watcher_identity(env,monkeypatch):
    certificate=boundary_fixture(env,monkeypatch)
    certificate['closed_identities']=certificate['closed_identities'][:1];put(m.BOUNDARY,certificate)
    with pytest.raises(ValueError,match='watcher PID'):m.boundary_gate(env)


@pytest.mark.parametrize('created',[float('nan'),float('inf'),0,-1])
def test_boundary_finite_positive_create_time(env,monkeypatch,created):
    certificate=boundary_fixture(env,monkeypatch)
    certificate['closed_identities'][0]['created']=created;put(m.BOUNDARY,certificate)
    with pytest.raises(ValueError,match='Finite positive'):m.boundary_gate(env)


def test_live_exact_original13_identity_refuses(env,monkeypatch):
    import psutil
    boundary_fixture(env,monkeypatch)
    class Same:
        def create_time(self):return 1
    monkeypatch.setattr(psutil,'Process',lambda pid:Same())
    with pytest.raises(ValueError,match='remains live'):m.boundary_gate(env)
