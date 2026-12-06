"""CPU synthetic temporary fixtures only; no actual evaluation/payload reads."""
import hashlib,json,time
from pathlib import Path
import pytest
from outputs.diagnostics.tight_paired_dagger_20261122_01 import run_test_continuation15 as m
from outputs.diagnostics.tight_paired_dagger_20261122_01 import shared_capacity15 as w


def put(path,row):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(row))


@pytest.fixture
def env(tmp_path,monkeypatch):
    root=tmp_path/'run';here=tmp_path/'audit';here.mkdir();owner=root/'owners/test_continuation15'
    for name in ['dispatches','launches','stage_exits','startup_stops']:(owner/name).mkdir(parents=True,exist_ok=True)
    test=root/'evaluation/test';test.mkdir(parents=True)
    for key,value in dict(ROOT=root,HERE=here,OWNER=owner,TEST=test,JOB=here/'job15.json',REGISTRY=here/'reg15.json',
        REVIEW=here/'review15.json',BOUNDARY=here/'boundary15.json',OUT=here/'driver15',LOGS=root/'logs15',
        WATCH_AUDIT=here/'watch15',SCHEDULE_LOCK=root/'schedule15.lock').items():monkeypatch.setattr(m,key,value)
    monkeypatch.setattr(w,'AUDIT',m.WATCH_AUDIT)
    value=dict(eligible_indices=list(m.ELIGIBLE),original_wave_session_sha256={})
    hashes={}
    for i in m.ELIGIBLE:
        wave=test/f'wave{i:02d}';wave.mkdir();put(wave/'plan.json',dict(resource_root=str(test),pairs={}))
        put(wave/'session.json',dict(deadline=m.DEADLINE));hashes[str(wave)]=m.digest(wave/'plan.json')
        value['original_wave_session_sha256'][str(wave/'session.json')]=m.digest(wave/'session.json')
    put(test/'registration.json',dict(wave_plan_sha256=hashes))
    put(m.REGISTRY,value);put(m.JOB,dict(fake_job15=True))
    reg13=here/'reg13.json';put(reg13,dict(fake13=True));monkeypatch.setattr(m.f,'REGISTRY',reg13)
    return value


class FakeProcess:
    pid=123
    def is_running(self):return True
    def cmdline(self):return ['python','-m',w.MODULE,'--audit',str(w.AUDIT),'--apply']
    def cwd(self):return str(w.watch.PROJECT)
    def create_time(self):return time.time()-2


def paused(env,monkeypatch,index=17):
    import psutil
    monkeypatch.setattr(psutil,'Process',lambda pid:FakeProcess())
    m.WATCH_AUDIT.mkdir();state=dict(utc=time.time(),pid=123,errors=[],schedule_conflicts=[],paused=True,
        reason='no_fresh_owned_telemetry',active_resource_roots=[],raw_monitor_rows=[],registered_workers_excluded=[])
    put(m.WATCH_AUDIT/'resource_watch_v4_status.json',state)
    backup=m.WATCH_AUDIT/'resource_watch_v4_backups_1_123';backup.mkdir()
    path=m.TEST/f'wave{index:02d}'/'concurrency.json';path.write_bytes(m.paused_schedule_bytes(None,123))
    receipt=backup/(hashlib.sha256(str(path).encode()).hexdigest()+'.json')
    put(receipt,dict(path=str(path),existed=False,base64=None,sha256=None));return path,receipt,state


def test_exact_new47_policy():
    assert m.ELIGIBLE==list(range(17,64)) and len(m.ELIGIBLE)==47
    assert m.POLICY['attempts_per_wave']==1 and m.POLICY['retry_consumed_wave'] is False
    assert m.POLICY['original_software_unfinished_indices']==[12,16]
    assert m.OWNER.name=='test_continuation15' and w.exact_spec(m.ROOT)['job']==m.JOB


def test_exact_live15_schedule_accepts(env,monkeypatch):
    path,receipt,state=paused(env,monkeypatch)
    with m.schedule_lock():assert m.guarded_wave(path.parent,env)['watcher_pid']==123


@pytest.mark.parametrize('mode',['wrong_pid','extra','stale','conflict','wrong_backup','original_existed'])
def test_unknown_cooperative_metadata_refused(env,monkeypatch,mode):
    path,receipt,state=paused(env,monkeypatch)
    if mode=='wrong_pid':value=m.read(path);value['paired_resource_watch_v4_pid']=14;put(path,value)
    elif mode=='extra':value=m.read(path);value['extra']=True;put(path,value)
    elif mode=='stale':state['utc']-=30;put(m.WATCH_AUDIT/'resource_watch_v4_status.json',state)
    elif mode=='conflict':state['schedule_conflicts']=[str(path)];put(m.WATCH_AUDIT/'resource_watch_v4_status.json',state)
    elif mode=='wrong_backup':put(receipt,dict(path='/other',existed=False,base64=None,sha256=None))
    else:put(receipt,dict(path=str(path),existed=True,base64='e30=',sha256='fake'))
    with pytest.raises(ValueError):m.verify_live_cooperative_schedule(path)


@pytest.mark.parametrize('entry',['boot.log','run_started.json','unknown.json'])
def test_any_runtime_artifact_refuses_even_with_pause(env,monkeypatch,entry):
    path,_,_=paused(env,monkeypatch);(path.parent/entry).touch()
    with pytest.raises(ValueError):m.guarded_wave(path.parent,env)


def test_launch_then_worker_fence_exactly_once(env,monkeypatch):
    monkeypatch.setattr(m,'validate',lambda: (env,{}));wave=m.TEST/'wave17'
    with pytest.raises(FileNotFoundError):m.dispatch_fence(wave,env)
    put(m.OWNER/'launches/wave17.json',dict(index=17,dispatch_attempt=1,registration_sha256=m.digest(m.REGISTRY)))
    m.dispatch_fence(wave,env);fence=m.read(m.OWNER/'dispatches/wave17.json')
    assert fence['index']==17 and fence['registration_sha256']==m.digest(m.REGISTRY)
    with pytest.raises(FileExistsError):m.dispatch_fence(wave,env)
    with pytest.raises(ValueError):m.dispatch_fence(m.TEST/'wave16',env)


def test_delegates_frozen13_worker_with_new_owner_and_restores(env,monkeypatch):
    monkeypatch.setattr(m,'validate',lambda: (env,{}));previous=m.f.OWNER;old=m.f.dispatch_fence;calls=[]
    def native(out):
        calls.append((out,m.f.OWNER,m.f.dispatch_fence,m.f.validate_binding()))
        raise RuntimeError('one body failure')
    monkeypatch.setattr(m.f,'worker',native)
    with pytest.raises(RuntimeError):m.worker(m.TEST/'wave17')
    assert len(calls)==1 and calls[0][1:]==(m.OWNER,m.dispatch_fence,env)
    assert m.f.OWNER==previous and m.f.dispatch_fence is old


def test_startup_abort_scoped_and_race_abandoned(env):
    status=dict(stage=0,command=['--output',str(m.TEST/'wave17')],pid=200,utc=1)
    put(m.OWNER/'project_status.json',status)
    first=m.startup_timeout(status,now=lambda:10)
    assert first['stop_written'] and not (m.OWNER/'STOP').exists()
    assert (m.OWNER/'startup_stops/wave17.json').exists()
    status=dict(stage=1,command=['--output',str(m.TEST/'wave18')],pid=201,utc=2)
    put(m.OWNER/'project_status.json',status)
    second=m.startup_timeout(status,now=lambda:11,after_intent=lambda:put(m.TEST/'wave18/initialization.json',dict(utc=3)))
    assert second['decision']=='abandoned' and not (m.OWNER/'startup_stops/wave18.json').exists()


def test_exit_without_reaping_never_recorded(env):
    with pytest.raises(ValueError):m.record_stage_exit(0,17,[], -6,child_reaped=False)
    assert not list((m.OWNER/'stage_exits').iterdir())
    row=m.record_stage_exit(0,17,[], -6)
    assert row['consumed'] and row['child_reaped'] and not row['software_completed'] and row['returncode']==-6


def queue_fixture(env,monkeypatch,returns):
    import subprocess
    from tools import tight_project
    monkeypatch.setattr(m,'ELIGIBLE',list(range(17,17+len(returns))))
    monkeypatch.setattr(m,'validate',lambda: (env,{}))
    monkeypatch.setattr(tight_project,'PROJECT',m.HERE);monkeypatch.chdir(m.HERE)
    monkeypatch.setitem(tight_project.ENTRIES,'paired_evaluate_continuation15',('evaluate',m.MODULE,[]))
    put(m.OWNER/'session.json',dict(deadline=m.DEADLINE,reserve_bytes=0))
    put(m.OWNER/'shared_resources.json',dict(actual_fake_monitor_fixture=True))
    events=[];children=[]
    class Child:
        def __init__(self,rc,name):self.returncode=rc;self.pid=200+len(children);self.name=name
        def poll(self):return self.returncode
        def wait(self,timeout=None):events.append(('reaped',self.name));self.returncode=0 if self.returncode is None else self.returncode;return self.returncode
    def popen(command,**kwargs):
        if 'visuotactile.state_resources' in command:return Child(None,'monitor')
        index=len(children);child=Child(returns[index],f'wave{17+index:02d}');events.append(('launch',child.name));children.append(child);return child
    monkeypatch.setattr(subprocess,'Popen',popen);monkeypatch.setattr(subprocess,'check_output',lambda *a,**k:'frozencommit\n')
    job=dict(version='tight_project_job_v1',operation='evaluate',resource_root=str(m.OWNER),
        stages=[dict(entry='paired_evaluate_continuation15',args=['worker','--output',str(m.TEST/f'wave{i:02d}')]) for i in m.ELIGIBLE])
    return job,events,children


def test_queue_reaps_failed_native_and_continues_next_once(env,monkeypatch):
    job,events,children=queue_fixture(env,monkeypatch,[0,-6,0]);m.execute_queue(job)
    assert events==[('launch','wave17'),('reaped','wave17'),('launch','wave18'),('reaped','wave18'),
                    ('launch','wave19'),('reaped','wave19'),('reaped','monitor')]
    complete=m.read(m.OWNER/'project_complete.json')
    assert complete['stages']==3 and complete['software_completed_stages']==2 and complete['software_unfinished_indices']==[18]
    assert complete['all_waves_software_completed'] is False
    assert m.read(m.OWNER/'project_nonzero_stages.json')['stages'][0]['returncode']==-6
    assert m.read(m.OWNER/'project_exit.json')['children_reaped']
    with pytest.raises(ValueError):m.execute_queue(job)
    assert len(children)==3


def test_global_stop_aborts_before_any_new_launch(env,monkeypatch):
    job,events,children=queue_fixture(env,monkeypatch,[0,0]);(m.OWNER/'STOP').touch()
    with pytest.raises(ValueError,match='global STOP'):m.execute_queue(job)
    assert not children and m.read(m.OWNER/'project_exit.json')['children_reaped']
    assert (m.OWNER/'project_failure.json').exists()


def test_consumed_empty_wave_log_blocks_next_without_retry(env,monkeypatch):
    job,events,children=queue_fixture(env,monkeypatch,[0,0]);(m.TEST/'wave18/empty_boot.log').touch()
    with pytest.raises(ValueError):m.execute_queue(job)
    assert len(children)==1 and m.read(m.OWNER/'stage_exits/wave17.json')['returncode']==0
    assert not (m.OWNER/'launches/wave18.json').exists()


def test_worker_command_exactly_one_worker_token(env,monkeypatch):
    from tools import tight_project
    monkeypatch.setitem(tight_project.ENTRIES,'paired_evaluate_continuation15',('evaluate',m.MODULE,[]))
    row=dict(version='tight_project_job_v1',operation='evaluate',stages=[dict(entry='paired_evaluate_continuation15',args=['worker','--output',str(m.TEST/'wave17')])])
    command=tight_project.commands(row,'evaluate')[0]
    assert command.count('worker')==1 and command[1:]==['-m',m.MODULE,'worker','--output',str(m.TEST/'wave17')]


def test_watcher_accepts_external_presence_without_veto(env):
    row=dict(utc=time.time(),pid=123,errors=[],schedule_conflicts=[],paused=False,reason='shared_capacity_available',
             active_resource_roots=['owner15'],raw_monitor_rows=[{}],registered_workers_excluded=[],
             external_gpu_processes=[{'pid':999}],external_test_python_processes=[{'pid':998}])
    assert w.startup_row(row,FakeProcess(),time.time())['external_presence_is_not_veto']
    row['reason']='remaining_capacity_below_reserve';row['paused']=True
    with pytest.raises(ValueError):w.startup_row(row,FakeProcess(),time.time(),allow_gap=True)


def boundary_fixture(env,monkeypatch):
    import psutil
    old=m.HERE/'owner14';old.mkdir();monkeypatch.setattr(m.a14,'OWNER',old)
    def absent(pid):raise psutil.NoSuchProcess(pid)
    monkeypatch.setattr(psutil,'Process',absent)
    artifacts={m.HERE/'driver_test_admission14/failure.json':dict(error='native -6'),
        m.HERE/'driver_test_admission14/driver_exit.json':dict(pid=1,returned_after_owned_helpers=True),
        m.HERE/'WATCHER14_ACTUAL_CLOSED.json':dict(pid=2,source_pid_reaped=True,conflicts=[],
            service=dict(MainPID='0',ActiveState='inactive',Result='success')),
        old/'project_failure.json':dict(error='stage3=-6'),old/'project_exit.json':dict(children_reaped=True),
        old/'project_job_started.json':dict(pid=3),old/'monitor.json':dict(pid=4),old/'project_status.json':dict(pid=5)}
    for path,value in artifacts.items():put(path,value)
    row=dict(status='actual_admission14_failed_closed_missing_only15_boundary',deadline=m.DEADLINE,
        all_admission14_actors_reaped=True,no_external_signals=True,eligible_indices=list(range(17,64)),
        all_consumed_indices=list(range(17)),software_unfinished_indices=[12,16],
        artifact_sha256={str(p):m.digest(p) for p in artifacts},
        closed_identities=[dict(pid=i,created=None if i==5 else 10+i) for i in range(1,6)])
    put(m.BOUNDARY,row);return row


def test_actual_boundary_accepts_unknown_birth_only_when_absent(env,monkeypatch):
    boundary_fixture(env,monkeypatch);assert m.boundary_gate()['eligible_indices']==list(range(17,64))


def test_live_unknown_birth_refuses(env,monkeypatch):
    import psutil
    boundary_fixture(env,monkeypatch)
    class Live:
        def create_time(self):return 19
    def lookup(pid):
        if pid==5:return Live()
        raise psutil.NoSuchProcess(pid)
    monkeypatch.setattr(psutil,'Process',lookup)
    with pytest.raises(ValueError,match='Unknown historical birth'):m.boundary_gate()


@pytest.mark.parametrize('mutation',['missing_actor','wrong_suffix','changed_artifact'])
def test_boundary_incomplete_or_changed_refuses(env,monkeypatch,mutation):
    row=boundary_fixture(env,monkeypatch)
    if mutation=='missing_actor':row['closed_identities']=row['closed_identities'][:-1];put(m.BOUNDARY,row)
    elif mutation=='wrong_suffix':row['eligible_indices']=[16,*row['eligible_indices']];put(m.BOUNDARY,row)
    else:put(m.a14.OWNER/'project_exit.json',dict(children_reaped=False))
    with pytest.raises(ValueError):m.boundary_gate()


def test_exact_prefix_empty_logs_and_fences_are_consumed(env,monkeypatch):
    old=m.HERE/'owner14';(old/'dispatches').mkdir(parents=True);monkeypatch.setattr(m.a14,'OWNER',old)
    for i in range(17):
        wave=m.TEST/f'wave{i:02d}';wave.mkdir();put(wave/'plan.json',{});put(wave/'session.json',{})
    for i in range(13):(m.TEST/f'project_stage_{i:02d}.log').touch()
    for i in range(4):(old/f'project_stage_{i:02d}.log').touch()
    for i in range(13,17):(old/'dispatches'/f'wave{i:02d}.json').touch()
    census=m.exact_consumed_census()
    assert census['consumed_indices']==list(range(17)) and len(census['eligible_indices'])==47
    (old/'project_stage_04.log').touch()
    with pytest.raises(ValueError):m.exact_consumed_census()


def test_spawn_failure_is_consumed_without_fabricated_returncode(env,monkeypatch):
    import subprocess
    job,events,children=queue_fixture(env,monkeypatch,[0])
    old=subprocess.Popen
    def failed(command,**kwargs):
        if 'visuotactile.state_resources' in command:return old(command,**kwargs)
        raise OSError('synthetic spawn failure')
    monkeypatch.setattr(subprocess,'Popen',failed)
    with pytest.raises(OSError):m.execute_queue(job)
    receipt=m.read(m.OWNER/'stage_exits/wave17.json')
    assert receipt['returncode'] is None and receipt['process_started'] is False and receipt['queue_aborted']
    assert (m.OWNER/'launches/wave17.json').exists() and not children
