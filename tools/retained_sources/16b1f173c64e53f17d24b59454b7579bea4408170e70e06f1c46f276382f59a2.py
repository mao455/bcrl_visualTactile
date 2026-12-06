"""Synthetic CPU-only boundary tests; no scientific module or GPU launches."""
from contextlib import contextmanager
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import threading
from types import SimpleNamespace

import pytest

SOURCE = Path(__file__).with_name('scoped_resource_wait10.py')
spec = importlib.util.spec_from_file_location('scoped_resource_wait10_tested', SOURCE)
waiter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(waiter)


class Clock:
    def __init__(self):
        self.value = 100.
        self.sleeps = []
        self.on_sleep = None

    def now(self):
        return self.value

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.value += seconds
        if self.on_sleep:
            self.on_sleep()


class FakePolicy:
    def __init__(self, root):
        self.deadline = 110.
        self.worker_root = root
        self.lease_roots = {root}
        self.used_lease_roots = set()
        self.stop = False
        self.invalid = False
        self.pause = False

    def check_controls(self, lease, deadline, now):
        if now >= deadline:
            raise TimeoutError('fixed deadline')
        if self.stop:
            raise InterruptedError('STOP')

    def validate(self, lease, now, cuda):
        if self.invalid:
            raise ValueError('invalid telemetry')

    def paused(self, lease):
        return self.pause


@pytest.fixture
def fake(tmp_path):
    clock = Clock()
    lease = SimpleNamespace(root=tmp_path, deadline=110., wait_s=0., check=lambda deadline=None: None)
    policy = FakePolicy(tmp_path)
    events = []
    return SimpleNamespace(clock=clock, lease=lease, policy=policy, events=events,
        kw=dict(now=clock.now, monotonic=clock.now, sleep=clock.sleep))


def invoke(fake, original, **kw):
    return waiter.wait_before_entry(original, fake.lease, fake.policy,
                                   fake.events.append, **fake.kw, **kw)


@pytest.mark.parametrize('message', sorted(waiter.RETRY_MESSAGES))
@pytest.mark.parametrize('failures', [1, 3])
def test_only_enter_reserve_is_retried_body_and_exit_once(fake, message, failures):
    counts = dict(enter=0, body=0, exit=0)
    @contextmanager
    def original(lease, **kw):
        counts['enter'] += 1
        if counts['enter'] <= failures:
            raise RuntimeError(message)
        try:
            yield 'entered'
        finally:
            counts['exit'] += 1
    with invoke(fake, original) as result:
        assert result == 'entered'
        counts['body'] += 1
    assert counts == dict(enter=failures+1, body=1, exit=1)
    assert fake.lease.wait_s == failures*.25
    assert fake.events[-1]['event'] == 'preentry_resumed'


@pytest.mark.parametrize('message', sorted(waiter.RETRY_MESSAGES))
def test_identical_body_errors_never_retry(fake, message):
    counts = dict(enter=0, exit=0)
    error = RuntimeError(message)
    @contextmanager
    def original(lease, **kw):
        counts['enter'] += 1
        try:
            yield
        finally:
            counts['exit'] += 1
    with pytest.raises(RuntimeError) as caught:
        with invoke(fake, original):
            raise error
    assert caught.value is error
    assert counts == dict(enter=1, exit=1)
    assert fake.clock.sleeps == []


def test_exit_error_not_retried(fake):
    count = []
    @contextmanager
    def original(lease, **kw):
        count.append('enter')
        yield
        count.append('exit')
        raise RuntimeError('RAM reserve')
    with pytest.raises(RuntimeError, match='RAM reserve'):
        with invoke(fake, original):
            count.append('body')
    assert count == ['enter', 'body', 'exit'] and not fake.clock.sleeps


class ReserveSubclass(RuntimeError):
    pass


@pytest.mark.parametrize('error', [
    ReserveSubclass('RAM reserve'), RuntimeError('RAM reserve extra'),
    RuntimeError('CUDA out of memory'), ValueError('Unknown CUDA allocator policy'),
    RuntimeError('Stale resource telemetry'), FileNotFoundError('monitor missing'),
    OSError('permission'), KeyError('ram_available_bytes')])
def test_unknown_or_invalid_enter_errors_hard_fail(fake, error):
    @contextmanager
    def original(lease, **kw):
        raise error
        yield
    with pytest.raises(type(error)) as caught:
        with invoke(fake, original):
            pytest.fail('body entered')
    assert caught.value is error and not fake.clock.sleeps


@pytest.mark.parametrize('event', ['stop_before', 'stop_during', 'deadline_before', 'deadline_during', 'bad_before', 'bad_during'])
def test_controls_and_telemetry_hard_fail_without_body(fake, event):
    enters = []
    @contextmanager
    def original(lease, **kw):
        enters.append(1)
        raise RuntimeError('RAM reserve')
        yield
    expected = InterruptedError if event.startswith('stop') else TimeoutError if event.startswith('deadline') else ValueError
    def trigger():
        if event.startswith('stop'):
            fake.policy.stop = True
        elif event.startswith('deadline'):
            fake.clock.value = fake.policy.deadline
        else:
            fake.policy.invalid = True
    if event.endswith('before'):
        trigger()
    else:
        fake.clock.on_sleep = trigger
    with pytest.raises(expected):
        with invoke(fake, original):
            pytest.fail('body entered')
    assert len(enters) == (0 if event.endswith('before') else 1)


def test_pause_poll_rechecks_invalid_telemetry_and_does_not_enter(fake):
    fake.policy.pause = True
    fake.clock.on_sleep = lambda: setattr(fake.policy, 'invalid', True)
    @contextmanager
    def original(lease, **kw):
        pytest.fail('pause entered original')
        yield
    with pytest.raises(ValueError, match='invalid telemetry'):
        with invoke(fake, original):
            pytest.fail('body entered')


@pytest.mark.parametrize('trigger', ['invalid', 'stop', 'deadline'])
def test_native_enter_internal_pause_checks_hard_fail_and_restore(fake, trigger):
    original_check = fake.lease.check
    @contextmanager
    def original(lease, **kw):
        lease.check(kw['deadline'])
        if trigger == 'invalid':
            fake.policy.invalid = True
        elif trigger == 'stop':
            fake.policy.stop = True
        else:
            fake.clock.value = fake.policy.deadline
        # Simulate FullLease's native cooperative-pause loop inside __enter__.
        lease.check(kw['deadline'])
        yield
    expected = ValueError if trigger == 'invalid' else InterruptedError if trigger == 'stop' else TimeoutError
    with pytest.raises(expected):
        with invoke(fake, original):
            pytest.fail('scientific body entered')
    assert fake.lease.check is original_check


def test_native_check_scope_restored_before_body_and_exit(fake):
    original_check = fake.lease.check
    @contextmanager
    def original(lease, **kw):
        assert lease.check is not original_check
        yield
        assert lease.check is original_check
    with invoke(fake, original):
        assert fake.lease.check is original_check


@pytest.mark.parametrize('deadline', [111., float('nan'), float('inf'), True, 0.])
def test_invalid_or_expanded_deadline_rejected(fake, deadline):
    with pytest.raises(ValueError, match='deadline'):
        with invoke(fake, lambda *a, **k: None, deadline=deadline):
            pytest.fail('body entered')


def test_stricter_deadline_used_and_body_rng_science_unchanged(fake):
    rng = random.Random(7091)
    reference = random.Random(7091)
    calls = []
    @contextmanager
    def original(lease, **kw):
        calls.append(kw['deadline'])
        if len(calls) < 4:
            raise RuntimeError('Configured disk reserve reached')
        yield
    science = dict(update=0, ema=0, exposure=0, history=[], sampling_cursor=0)
    with invoke(fake, original, deadline=109.):
        science.update(update=1, ema=1, exposure=1, history=[rng.random()], sampling_cursor=1)
    assert calls == [109.]*4
    assert science == dict(update=1, ema=1, exposure=1, history=[reference.random()], sampling_cursor=1)


def test_cached_shorter_session_deadline_cannot_be_overridden(fake):
    fake.policy.session_bindings={fake.lease.root:dict(deadline=108.,training_deadline=107.)}
    seen=[]
    @contextmanager
    def original(lease, **kw):
        seen.append(kw['deadline'])
        yield
    with invoke(fake,original,deadline=109.):
        pass
    assert seen==[107.]


def test_original_exit_receives_exact_body_exception(fake):
    received = []
    class Manager:
        def __enter__(self):
            return 42
        def __exit__(self, kind, value, traceback):
            received.append((kind, value, traceback))
            return False
    error = ArithmeticError('scientific failure')
    with pytest.raises(ArithmeticError) as caught:
        with invoke(fake, lambda *a, **k: Manager()) as value:
            assert value == 42
            raise error
    assert caught.value is error
    assert len(received) == 1 and received[0][0] is ArithmeticError
    assert received[0][1] is error and received[0][2] is not None


def test_scoped_exact_class_root_worker_and_restore(fake, monkeypatch):
    calls = []
    class Lease:
        @contextmanager
        def block(self, **kw):
            calls.append(Path(self.root).name)
            yield
    class OtherLease(Lease):
        pass
    original = Lease.block
    monkeypatch.setattr(sys, 'argv', ['module', 'mode', '--root', str(fake.policy.worker_root)])
    lease = Lease();lease.root=fake.lease.root;lease.wait_s=0.;lease.deadline=110.;lease.check=lambda deadline=None: None
    other = OtherLease();other.root=lease.root
    foreign = Lease();foreign.root=lease.root/'foreign'
    with waiter.installed(fake.policy, fake.events.append, lease_class=Lease, **fake.kw):
        with lease.block():
            pass
        with other.block():
            pass
        with foreign.block():
            pass
        monkeypatch.setattr(sys, 'argv', ['module', '--root', str(lease.root/'other')])
        with lease.block():
            pass
    assert Lease.block is original
    assert len(calls) == 4 and fake.policy.used_lease_roots == {str(lease.root)}


@pytest.fixture
def registered(tmp_path):
    project = tmp_path
    source = project/'visuotactile/state_resources.py'
    source.parent.mkdir();source.write_text('# synthetic production source\n')
    owner = project/'owner';owner.mkdir()
    backend = project/'learning/A/backend';backend.mkdir(parents=True)
    telemetry = owner/'shared_resources.json'
    telemetry.write_text(json.dumps(dict(utc_epoch=100., ram_available_bytes=11*2**30, gpu_free_mib=5000)))
    (backend/'shared_resources.json').symlink_to(telemetry)
    session=dict(resource_policy='full_gpu_v1', resources=dict(min_gpu_free_mib=4096,
        min_ram_gib=10,min_disk_gib=12),reserve_bytes=12*2**30,
        deadline=waiter.ORIGINAL_DEADLINE,training_deadline=waiter.ORIGINAL_DEADLINE)
    (backend/'session.json').write_text(json.dumps(session))
    command=['-m','tools.tight_finish','residual_cache','--root',str(backend)]
    registry=project/'registry.json'
    cfg=dict(version=waiter.VERSION,wrapper_sha256=waiter.digest(SOURCE),
        state_resources_sha256=waiter.digest(source),original_deadline=waiter.ORIGINAL_DEADLINE,
        stop_paths=[str(owner/'STOP')],commands=dict(cacheA=dict(argv=command,
            worker_root=str(backend),lease_roots=[str(backend)],telemetry_path=str(telemetry))))
    registry.write_text(json.dumps(dict(scoped_resource_wait10=cfg)))
    policy=waiter.LaunchPolicy(registry,'cacheA',command,project=project)
    return SimpleNamespace(project=project,source=source,owner=owner,backend=backend,
        telemetry=telemetry,session=session,command=command,registry=registry,cfg=cfg,policy=policy)


@pytest.mark.parametrize('key,value', [
    ('ram_available_bytes', float('nan')),('ram_available_bytes', True),
    ('ram_available_bytes', -1),('gpu_free_mib',float('inf')),('gpu_free_mib',None),
    ('utc_epoch',91.),('utc_epoch',103.),('utc_epoch',False)])
def test_actual_validator_rejects_invalid_real_telemetry(registered,key,value):
    row=json.loads(registered.telemetry.read_text());row[key]=value
    registered.telemetry.write_text(json.dumps(row))
    with pytest.raises(ValueError,match='telemetry'):
        registered.policy.validate(SimpleNamespace(root=registered.backend),100.,True)


def test_low_finite_capacity_is_valid_and_original_enter_decides(registered):
    row=dict(utc_epoch=100.,ram_available_bytes=1,gpu_free_mib=0)
    registered.telemetry.write_text(json.dumps(row))
    assert registered.policy.validate(SimpleNamespace(root=registered.backend),100.,True)==row


def test_session_is_not_reparsed_per_telemetry_or_pause_check(registered,monkeypatch):
    original=waiter.mutable_read;reads=[]
    def read(path):
        reads.append(Path(path))
        return original(path)
    monkeypatch.setattr(waiter,'mutable_read',read)
    lease=SimpleNamespace(root=registered.backend)
    for _ in range(5):
        registered.policy.validate(lease,100.,True)
        registered.policy.paused(lease)
    assert reads==[registered.backend/'shared_resources.json',
                   registered.backend/'concurrency.json']*5


@pytest.mark.parametrize('mutation',['content','config','inode','mtime','mode'])
def test_cached_session_any_identity_or_config_mutation_hard_fails(registered,mutation):
    path=registered.backend/'session.json'
    if mutation=='content':path.write_text(path.read_text()+'\n')
    elif mutation=='config':
        row=json.loads(path.read_text());row['training_deadline']-=1;path.write_text(json.dumps(row))
    elif mutation=='inode':
        alternate=path.with_suffix('.replacement');alternate.write_bytes(path.read_bytes());os.replace(alternate,path)
    elif mutation=='mtime':
        s=path.stat();os.utime(path,ns=(s.st_atime_ns,s.st_mtime_ns+1))
    else:path.chmod(0o600 if path.stat().st_mode & 0o077 else 0o644)
    lease=SimpleNamespace(root=registered.backend)
    with pytest.raises(ValueError,match='session changed'):
        registered.policy.validate(lease,100.,True)
    with pytest.raises(ValueError,match='session changed'):
        registered.policy.paused(lease)


@pytest.mark.parametrize('resource', ['disk', 'ram', 'gpu'])
def test_actual_fulllease_preentry_reserve_then_success_cpu_only(registered,monkeypatch,resource):
    from visuotactile import state_resources as native
    clock=Clock();events=[];bodies=[]
    state=dict(disk=12*2**30,ram=11*2**30,gpu=5000)
    state[resource]=1
    def telemetry():
        registered.telemetry.write_text(json.dumps(dict(utc_epoch=clock.now(),
            ram_available_bytes=state['ram'],gpu_free_mib=state['gpu'])))
    def recover():
        state.update(disk=12*2**30,ram=11*2**30,gpu=5000)
        telemetry()
    telemetry();clock.on_sleep=recover
    monkeypatch.setattr(native.time,'time',clock.now)
    monkeypatch.setattr(native.shutil,'disk_usage',lambda path:SimpleNamespace(free=state['disk']))
    monkeypatch.setattr(sys,'argv',['tools.tight_finish']+registered.command[2:])
    lease=native.FullLease(registered.backend,deadline=waiter.ORIGINAL_DEADLINE)
    original=native.FullLease.block
    with waiter.installed(registered.policy,events.append,now=clock.now,
                          monotonic=clock.now,sleep=clock.sleep):
        with lease.block(cuda=True):
            # No torch/CUDA call: the synthetic session has no allocator file.
            bodies.append('one scientific body')
    assert native.FullLease.block is original
    assert bodies==['one scientific body'] and len(clock.sleeps)==1
    assert events[0]['reason'] in waiter.RETRY_MESSAGES


@pytest.mark.parametrize('change', ['limit','attachment','missing','malformed'])
def test_session_attachment_and_bad_telemetry_hard_fail(registered, change):
    if change=='limit':
        row=registered.session;row['resources']['min_ram_gib']=9
        (registered.backend/'session.json').write_text(json.dumps(row))
    elif change=='attachment':
        (registered.backend/'shared_resources.json').unlink()
        (registered.backend/'shared_resources.json').write_text(registered.telemetry.read_text())
    elif change=='missing':
        registered.telemetry.unlink()
    else:
        registered.telemetry.write_text('bad json')
    with pytest.raises((ValueError,FileNotFoundError)):
        registered.policy.validate(SimpleNamespace(root=registered.backend),100.,True)


@pytest.mark.parametrize('change', ['wrapper_sha','state_sha','deadline','argv','module'])
def test_registration_exact_source_command_and_deadline(registered,change):
    cfg=registered.cfg;command=list(registered.command)
    if change=='wrapper_sha':cfg['wrapper_sha256']='bad'
    elif change=='state_sha':cfg['state_resources_sha256']='bad'
    elif change=='deadline':cfg['original_deadline']+=1
    elif change=='argv':command+=['--smoke']
    else:
        command[1]='other.module';cfg['commands']['cacheA']['argv']=command
    registered.registry.write_text(json.dumps(dict(scoped_resource_wait10=cfg)))
    with pytest.raises(ValueError):
        waiter.LaunchPolicy(registered.registry,'cacheA',command,project=registered.project)


def test_cli_runpy_preserves_module_arguments_and_restores(monkeypatch, registered):
    outputs = registered.project/'outputs';outputs.mkdir()
    receipt=outputs/'receipt'
    previous=list(sys.argv)
    seen=[]
    @contextmanager
    def install(policy,emit):
        seen.append('installed')
        yield
        seen.append('restored')
    def run(module,*,run_name,alter_sys):
        assert module=='tools.tight_finish' and run_name=='__main__' and alter_sys is True
        assert sys.argv==['tools.tight_finish']+registered.command[2:]
        seen.append('scientific_called_once')
    factory=waiter.LaunchPolicy
    monkeypatch.setattr(waiter,'LaunchPolicy',lambda *a: factory(*a,project=registered.project))
    monkeypatch.setattr(waiter,'HERE',outputs)
    monkeypatch.setattr(waiter,'installed',install)
    monkeypatch.setattr(waiter.runpy,'run_module',run)
    waiter.main(['--registration',str(registered.registry),'--command-key','cacheA',
        '--receipt-dir',str(receipt),'--']+registered.command)
    assert sys.argv==previous and seen==['installed','scientific_called_once','restored']
    assert json.loads((receipt/'exit.json').read_text())['body_retries']==0
    assert json.loads((receipt/'exit.json').read_text())['success'] is True


def atomic_json(path, row):
    replacement = path.with_name(path.name + '.writer')
    replacement.write_text(json.dumps(row))
    os.replace(replacement, path)


def replacement_thread(path, ready, done, errors, replacement):
    try:
        assert ready.wait(3), 'reader did not reach its race boundary'
        atomic_json(path, replacement)
    except BaseException as error:
        errors.append(error)
    finally:
        done.set()


@pytest.mark.parametrize('version', ['08', '09'])
def test_strict_path_reader_rejects_real_atomic_replace(tmp_path, monkeypatch, version):
    """08's mutable false failure; 09 keeps this strict immutable contract."""
    source = SOURCE.with_name('scoped_resource_wait'+version+'.py')
    spec = importlib.util.spec_from_file_location('preserved_scoped_race'+version, source)
    old = importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    path = tmp_path/'telemetry.json';path.write_text('{"snapshot": 1}')
    ready, done, errors = threading.Event(), threading.Event(), []
    thread = threading.Thread(target=replacement_thread,
        args=(path, ready, done, errors, dict(snapshot=2)))
    original = Path.read_bytes
    def read_bytes(opened):
        if opened == path:
            ready.set();assert done.wait(3)
        return original(opened)
    monkeypatch.setattr(Path, 'read_bytes', read_bytes)
    thread.start()
    try:
        with pytest.raises(ValueError, match='changed during read'):
            old.small_bytes(path)
    finally:
        ready.set();thread.join(3)
    assert not thread.is_alive() and errors == []


def test_10_fd_reader_accepts_real_atomic_unlink_of_open_inode(tmp_path, monkeypatch):
    path = tmp_path/'telemetry.json';path.write_text('{"snapshot": 1}')
    ready, done, errors = threading.Event(), threading.Event(), []
    thread = threading.Thread(target=replacement_thread,
        args=(path, ready, done, errors, dict(snapshot=2)))
    original = os.fstat;stats=[]
    def fstat(descriptor):
        row = original(descriptor);stats.append(row)
        if len(stats) == 1:
            ready.set();assert done.wait(3)
        return row
    monkeypatch.setattr(os, 'fstat', fstat)
    thread.start()
    try:
        assert waiter.mutable_read(path) == dict(snapshot=1)
    finally:
        ready.set();thread.join(3)
    assert not thread.is_alive() and errors == [] and len(stats) == 2
    assert stats[0].st_nlink == 1 and stats[1].st_nlink == 0
    assert path.read_text() == json.dumps(dict(snapshot=2))


def test_10_already_unlinked_fd_allows_delayed_ctime_completion(tmp_path, monkeypatch):
    path=tmp_path/'telemetry.json';path.write_text('{"snapshot": 1}')
    original=os.fstat;calls=0
    def fstat(descriptor):
        nonlocal calls
        calls+=1;row=original(descriptor)
        fields={name:getattr(row,name) for name in (
            'st_dev','st_ino','st_mode','st_size','st_mtime_ns','st_ctime_ns','st_nlink')}
        fields.update(st_nlink=0,st_ctime_ns=row.st_ctime_ns+calls)
        return SimpleNamespace(**fields)
    monkeypatch.setattr(os,'fstat',fstat)
    assert waiter.mutable_read(path) == dict(snapshot=1) and calls == 2


@pytest.mark.parametrize('mode', ['size', 'same_size', 'restored_mtime'])
def test_10_inplace_mutation_hardfails_even_if_mtime_restored(tmp_path, monkeypatch, mode):
    path = tmp_path/'telemetry.json';path.write_text('{"snapshot": 1}')
    before = path.stat();original = os.fstat;calls=0
    def fstat(descriptor):
        nonlocal calls
        row = original(descriptor);calls += 1
        if calls == 1:
            path.write_text('{"snapshot": 22}' if mode == 'size' else '{"snapshot": 2}')
            if mode == 'restored_mtime':
                os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        return row
    monkeypatch.setattr(os, 'fstat', fstat)
    with pytest.raises(ValueError, match='changed in place'):
        waiter.mutable_read(path)


@pytest.mark.parametrize('kind', ['fifo', 'directory', 'oversize', 'truncated_json'])
def test_10_mutable_reader_rejects_nonregular_oversize_and_truncated(tmp_path, kind):
    path = tmp_path/'metadata'
    if kind == 'fifo':os.mkfifo(path)
    elif kind == 'directory':path.mkdir()
    elif kind == 'oversize':path.write_text('{"value": 12345}')
    else:path.write_text('{"value":')
    with pytest.raises((ValueError, IsADirectoryError)):
        waiter.mutable_read(path, limit=8 if kind == 'oversize' else 1024)


def test_10_mutable_reader_opens_path_once(tmp_path, monkeypatch):
    path = tmp_path/'telemetry.json';path.write_text('{"snapshot": 1}')
    calls=[];original=os.open
    def opened(name, *args, **kwargs):
        calls.append(Path(name));return original(name, *args, **kwargs)
    monkeypatch.setattr(os, 'open', opened)
    assert waiter.mutable_read(path) == dict(snapshot=1)
    assert calls == [path]


def test_10_optional_pause_schedule_deletion_between_checks_means_unpaused(registered, monkeypatch):
    path=registered.backend/'concurrency.json'
    atomic_json(path, dict(pause_groups=['G00']))
    original=waiter.mutable_read
    def mutable(opened, *args, **kwargs):
        if Path(opened) == path:path.unlink()
        return original(opened, *args, **kwargs)
    monkeypatch.setattr(waiter, 'mutable_read', mutable)
    assert registered.policy.paused(SimpleNamespace(root=registered.backend)) is False
    registered.telemetry.unlink()
    with pytest.raises(FileNotFoundError):
        registered.policy.validate(SimpleNamespace(root=registered.backend),100.,True)


def test_10_validate_and_pause_use_mutable_only_sessions_remain_strict(registered, monkeypatch):
    calls=[];original=waiter.mutable_read
    def mutable(path, *args, **kwargs):
        calls.append(Path(path));return original(path, *args, **kwargs)
    monkeypatch.setattr(waiter, 'mutable_read', mutable)
    lease=SimpleNamespace(root=registered.backend)
    atomic_json(registered.telemetry, dict(utc_epoch=100.,ram_available_bytes=1,gpu_free_mib=0))
    atomic_json(registered.backend/'concurrency.json',dict(pause_groups=[]))
    assert registered.policy.validate(lease,100.,True)['gpu_free_mib'] == 0
    assert registered.policy.paused(lease) is False
    assert calls == [registered.backend/'shared_resources.json', registered.backend/'concurrency.json']


@pytest.mark.parametrize('kind', ['telemetry', 'concurrency'])
def test_10_real_concurrent_atomic_writer_keeps_all_reads_valid(registered, kind):
    path = registered.telemetry if kind == 'telemetry' else registered.backend/'concurrency.json'
    lease=SimpleNamespace(root=registered.backend)
    def row(index):
        return (dict(utc_epoch=100.,ram_available_bytes=11*2**30,gpu_free_mib=5000,sequence=index)
                if kind == 'telemetry' else dict(pause_groups=[], sequence=index))
    atomic_json(path,row(0))
    ready=threading.Event();errors=[]
    def writer():
        try:
            ready.wait(3)
            for index in range(1,201):atomic_json(path,row(index))
        except BaseException as error:errors.append(error)
    thread=threading.Thread(target=writer);thread.start();ready.set()
    try:
        for _ in range(400):
            if kind == 'telemetry':
                assert registered.policy.validate(lease,100.,True)['gpu_free_mib'] == 5000
            else:assert registered.policy.paused(lease) is False
    finally:thread.join(3)
    assert not thread.is_alive() and errors == []


@pytest.mark.parametrize('groups,paused,expected', [
    (('G00','G10'), [None,'A','B','G00','G10','G01','G11'], True),
    (('G00','G10'), [None], True),
    (('G00','G10'), [], False),
    (('G00','G10'), ['A'], False),
    (('A','B'), [None,'A','B'], True),
    (('A','B'), [None], False),
    (('A','B'), ['B'], False),
    (('A','B'), ['A'], True),
])
def test_native_null_sentinel_and_group_membership_match(registered,groups,paused,expected):
    lease=SimpleNamespace(root=registered.backend)
    registered.policy.session_bindings[registered.backend]['groups']=groups
    atomic_json(registered.backend/'concurrency.json',dict(pause_groups=paused))
    native_group=next((part for part in registered.backend.parts if part in set(groups)),None)
    assert (native_group in paused) is expected
    assert registered.policy.paused(lease) is expected

@pytest.mark.parametrize('bad', [[1],[True],[{}],[[]],'all',None])
def test_null_pause_fix_keeps_malformed_schedule_rejection(registered,bad):
    atomic_json(registered.backend/'concurrency.json',dict(pause_groups=bad))
    with pytest.raises(ValueError,match='Invalid owned pause schedule'):
        registered.policy.paused(SimpleNamespace(root=registered.backend))


def test_actual_native_fulllease_null_pause_resumes_once_without_cuda(registered,monkeypatch):
    from visuotactile import state_resources as native
    clock=Clock();events=[];bodies=[]
    path=registered.backend/'concurrency.json'
    atomic_json(path,dict(pause_groups=[None,'A','B','G00','G10','G01','G11']))
    def resume():
        atomic_json(path,dict(pause_groups=[]))
        atomic_json(registered.telemetry,dict(utc_epoch=clock.now(),
            ram_available_bytes=11*2**30,gpu_free_mib=5000))
    clock.on_sleep=resume
    monkeypatch.setattr(native.time,'time',clock.now)
    monkeypatch.setattr(native.time,'sleep',clock.sleep)
    monkeypatch.setattr(native.shutil,'disk_usage',lambda p:SimpleNamespace(free=12*2**30))
    monkeypatch.setattr(sys,'argv',['tools.tight_finish']+registered.command[2:])
    lease=native.FullLease(registered.backend,deadline=waiter.ORIGINAL_DEADLINE)
    original=native.FullLease.block
    with waiter.installed(registered.policy,events.append,now=clock.now,
                          monotonic=clock.now,sleep=clock.sleep):
        with lease.block(cuda=False):bodies.append('one scientific body')
    assert native.FullLease.block is original
    assert bodies==['one scientific body'] and len(clock.sleeps)==1
    assert events[0]['reason']=='owned_group_paused'
    assert lease.wait_s>=.25
