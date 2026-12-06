"""Independent CPU fixtures; never invoke an owner, simulator or real signal."""
import ast
import copy
import hashlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace, ModuleType

import pytest

HERE = Path(__file__).resolve().parent


def load_function(filename, name, **namespace):
    tree = ast.parse((HERE/filename).read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(HERE/filename), 'exec'), namespace)
    return namespace[name]


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream)


def require(value, message):
    if not value:
        raise ValueError(message)


class Done:
    def __init__(self, observations=1):
        self.observations = observations
    def wait(self, seconds):
        self.observations -= 1
        return self.observations < 0


def watchdog(*, reader=read, writer=write):
    expired = load_function('run_eval_recovery12.py', 'startup_expired', STARTUP_SECONDS=1800)
    return load_function('run_eval_recovery12.py', 'startup_watchdog', STARTUP_SECONDS=1800,
        startup_expired=expired, original=SimpleNamespace(read=reader), write_new=writer,
        time=SimpleNamespace(time=lambda: 2000), Path=Path)


@pytest.fixture
def native_status(tmp_path):
    root = tmp_path/'test'; root.mkdir()
    receipts = tmp_path/'receipts'; receipts.mkdir()
    wave = root/'wave00'; wave.mkdir()
    write(root/'project_status.json', {'stage': 0, 'pid': 777, 'command': ['native']})
    write(wave/'run_started.json', {'utc': 100})
    return root, receipts, wave


def test_real_project_commands_has_exactly_one_worker_and_original_job(monkeypatch, tmp_path):
    from tools import tight_project
    monkeypatch.setattr(tight_project, 'ENTRIES', dict(tight_project.ENTRIES))
    monkeypatch.setattr(sys, 'argv', ['fixture', 'project', 'evaluate', '--job', 'frozen.json'])
    job = dict(version='tight_project_job_v1', operation='evaluate', resource_root=str(tmp_path),
        stages=[dict(entry='paired_evaluate', args=['worker', '--output', str(tmp_path/f'wave{i:02d}')]) for i in range(64)])
    before = copy.deepcopy(job); observed = []
    def main():
        observed.extend(tight_project.commands(job, 'evaluate'))
        assert sys.argv == ['fixture', 'evaluate', '--job', 'frozen.json']
    monkeypatch.setattr(tight_project, 'main', main)
    project = load_function('eval_startup12.py', 'project', sys=sys, MODULE='fixture.eval_startup12')
    project()
    assert job == before and len(observed) == 64
    for index, command in enumerate(observed):
        assert command == [sys.executable, '-m', 'fixture.eval_startup12', 'worker', '--output', str(tmp_path/f'wave{index:02d}')]
        assert command.count('worker') == 1


@pytest.mark.parametrize('elapsed,initialized,expected', [(885.5,False,False),(1799.999,False,False),(1800,False,True),(2000,True,False)])
def test_startup_boundary_keeps_observed885second_initialization(elapsed, initialized, expected):
    expired = load_function('run_eval_recovery12.py', 'startup_expired', STARTUP_SECONDS=1800)
    assert expired(elapsed,0,initialized=initialized) is expected


@pytest.mark.parametrize('invalid', [True,None,'0',float('nan'),float('inf')])
def test_invalid_startup_timestamp_rejected(invalid):
    expired = load_function('run_eval_recovery12.py', 'startup_expired', STARTUP_SECONDS=1800)
    with pytest.raises(ValueError): expired(invalid,0,initialized=False)


def test_watchdog_only_stops_consumed_uninitialized_native_wave(native_status):
    root, receipts, wave = native_status
    watchdog()(Done(),test_root=root,receipt_root=receipts,now=lambda:2000)
    record=read(receipts/'startup_timeout_wave00.json')
    assert (root/'STOP').exists()
    assert record['entire_wave_consumed'] is True and record['rerun'] is False and record['physical_steps_unknown'] is True
    assert record['worker_pid']==777 and record['wave']==str(wave) and record['startup_seconds']==1800
    assert not (root/'wave01').exists()


def test_watchdog_ignores_initialized_wave_even_after_budget(native_status):
    root, receipts, wave = native_status
    write(wave/'initialization.json',{})
    watchdog()(Done(),test_root=root,receipt_root=receipts,now=lambda:10000)
    assert not (root/'STOP').exists() and not list(receipts.iterdir())


def test_watchdog_never_stops_a_wave_before_its_run_started_receipt(native_status):
    root, receipts, wave = native_status
    (wave/'run_started.json').unlink()
    watchdog()(Done(),test_root=root,receipt_root=receipts,now=lambda:10000)
    assert not (root/'STOP').exists() and not list(receipts.iterdir())


def test_watchdog_rechecks_native_initialization_after_first_check(native_status):
    root, receipts, wave = native_status
    calls=[]
    def now():
        calls.append(True)
        if len(calls)==1: write(wave/'initialization.json',{})
        return 10000
    watchdog()(Done(),test_root=root,receipt_root=receipts,now=now)
    assert not (root/'STOP').exists() and not list(receipts.iterdir())


def test_watchdog_does_not_stop_a_different_stage_after_status_changes(native_status):
    root, receipts, wave = native_status
    def reader(path):
        value=read(path)
        if Path(path)==root/'project_status.json' and len(calls): return dict(value,stage=1)
        if Path(path)==root/'project_status.json': calls.append(True)
        return value
    calls=[]
    watchdog(reader=reader)(Done(),test_root=root,receipt_root=receipts,now=lambda:10000)
    assert not (root/'STOP').exists() and not list(receipts.iterdir())


def test_watchdog_rechecks_initialization_after_durable_timeout_receipt(native_status):
    """fsync can yield long enough for legitimate initialization to complete."""
    root, receipts, wave = native_status
    def writer(path,value):
        write(path,value)
        if Path(path).name.startswith('startup_timeout_wave'):
            write(wave/'initialization.json',{})
    watchdog(writer=writer)(Done(),test_root=root,receipt_root=receipts,now=lambda:10000)
    assert not (root/'STOP').exists(), 'Initialized worker must survive receipt-write race'


def test_watchdog_rechecks_stage_after_durable_timeout_receipt(native_status):
    """A stale timeout must not stop a newly advanced native stage."""
    root, receipts, wave = native_status
    def writer(path,value):
        write(path,value)
        if Path(path).name.startswith('startup_timeout_wave'):
            overwrite(root/'project_status.json',dict(stage=1,pid=888,command=['new native']))
    watchdog(writer=writer)(Done(),test_root=root,receipt_root=receipts,now=lambda:10000)
    assert not (root/'STOP').exists(), 'Advanced stage must survive old receipt-write race'


@pytest.mark.parametrize('invalid', [-1,64,True,'0'])
def test_invalid_stage_is_terminal_without_rerun(native_status, invalid):
    root, receipts, wave = native_status
    (root/'project_status.json').write_text(json.dumps({'stage':invalid,'pid':777}))
    watchdog()(Done(),test_root=root,receipt_root=receipts,now=lambda:10000)
    assert (root/'STOP').exists() and (receipts/'startup_watchdog_error.json').exists()
    assert not list(receipts.glob('startup_timeout_wave*.json'))
    assert not (root/'wave01').exists()


def test_environment_wrapper_preserves_backend_lease_and_exact_arguments(tmp_path):
    wrap=load_function('eval_startup12.py','instrumented_environment',Path=Path)
    out=tmp_path.resolve();calls=[];backend={'kit_tasking_threads':8,'physics_threads':2};lease=object();sentinel=object()
    def native(*args,**kwargs): calls.append((args,kwargs));return sentinel
    assert wrap(native,out)(out,True,lease=lease,num_envs=4,execution_backend=backend,camera_content_validation=True) is sentinel
    assert calls==[((out,True),dict(lease=lease,num_envs=4,execution_backend=backend,camera_content_validation=True,startup_diagnostics=True))]
    assert calls[0][1]['execution_backend'] is backend and calls[0][1]['lease'] is lease
    with pytest.raises(ValueError):wrap(native,out)(out/'other')
    assert len(calls)==1


def test_native_environment_failure_is_propagated_once(tmp_path):
    wrap=load_function('eval_startup12.py','instrumented_environment',Path=Path);calls=[]
    def failed(*args,**kwargs):calls.append(True);raise RuntimeError('native startup failed')
    with pytest.raises(RuntimeError,match='native startup failed'):wrap(failed,tmp_path)(tmp_path)
    assert calls==[True]


@pytest.fixture
def worker_validation(tmp_path, monkeypatch):
    root=tmp_path/'run';root.mkdir();output=root/'evaluation/test/wave00';output.mkdir(parents=True)
    code=tmp_path/'diagnostic.py';code.write_text('frozen fixture')
    digest=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    registry=tmp_path/'registry.json';pairs={'A_new':{'frontend_sha256':'a'},'B_new':{'frontend_sha256':'b'},'A_parent':{'frontend_sha256':'c'},'B_parent':{'frontend_sha256':'d'}}
    value={'original_deadline':1795684571.2261844,'orchestration_sha256':{str(code):digest(code)},'frozen_pairs':pairs,'cohorts_sha256':'cohort'}
    write(registry,value);write(root/'session.json',{'deadline':value['original_deadline']})
    plan={'kind':'autonomous','expert_permission':False};freeze={'cohort':'test','pairs':copy.deepcopy(pairs),'cohorts_sha256':'cohort'}
    fake=ModuleType('tools.tight_paired_evaluate');fake.validate_wave=lambda out:(plan,freeze)
    monkeypatch.setitem(sys.modules,'tools.tight_paired_evaluate',fake)
    compact=ModuleType('visuotactile.compact');compact.sha256=digest
    monkeypatch.setitem(sys.modules,'visuotactile.compact',compact)
    validate=load_function('eval_startup12.py','validate',Path=Path,ROOT=root,REGISTRY=registry,read=read,time=SimpleNamespace(time=lambda:1000))
    return SimpleNamespace(root=root,output=output,registry=registry,value=value,freeze=freeze,plan=plan,code=code,validate=validate)


def test_worker_preserves_exact_pair_cohort_and_deadline(worker_validation):
    f=worker_validation
    assert f.validate(f.output)==(f.plan,f.freeze)
    f.freeze['pairs']['A_new']['frontend_sha256']='changed'
    with pytest.raises(ValueError,match='four-policy'):f.validate(f.output)


@pytest.mark.parametrize('mutation',['deadline','cohort','cohort_sha','source','other_path'])
def test_worker_rejects_scientific_or_source_identity_changes(worker_validation,mutation):
    f=worker_validation;output=f.output
    if mutation=='deadline':(f.root/'session.json').write_text(json.dumps({'deadline':1795684572.2261844}))
    elif mutation=='cohort':f.freeze['cohort']='development'
    elif mutation=='cohort_sha':f.freeze['cohorts_sha256']='different'
    elif mutation=='source':f.code.write_text('changed')
    elif mutation=='other_path':output=f.root/'evaluation/test/wave64'
    with pytest.raises(ValueError):f.validate(output)


def test_remaining_stages_retain_original_order_and_only_wrap_test():
    sentinel=[('train', ['old'],True),('summarize_development',['summary','development'],True),('prepare_test',['prepare','test'],False),('evaluate_test',['native'],True),('summarize_test',['summary','test'],True),('audit_collection_cuda_noise_recovery05',['audit'],True)]
    remaining=load_function('run_eval_recovery12.py','stages',prior=SimpleNamespace(stages=lambda:copy.deepcopy(sentinel)),WORKER_MODULE='reviewed.eval_startup12',CONFIG=Path('/frozen/config'))
    rows=list(remaining());assert [x[0] for x in rows]==[x[0] for x in sentinel[1:]]
    assert rows[0]==sentinel[1] and rows[1]==sentinel[2] and rows[3:]==sentinel[4:]
    assert rows[2]==('evaluate_test',['-m','reviewed.eval_startup12','project','evaluate','--job','/frozen/config/evaluate_test.json'],True)
    assert len({x[0] for x in rows})==len(rows)


@pytest.fixture
def capacity_source():
    """Extract CPU decision code without importing psutil or runtime helpers."""
    native_rows=[dict(name='development',module='tools.tight_paired_evaluate'),
                 dict(name='test',module='tools.tight_paired_evaluate'),
                 dict(name='backend_recovery10',module='fixture.backend')]
    prior=SimpleNamespace(specs=lambda root,config:copy.deepcopy(native_rows),inspect=object(),MODULE='fixture.prior')
    m=SimpleNamespace(MODULE='outputs.diagnostics.tight_paired_dagger_20261122_01.shared_capacity12',
        WORKER='outputs.diagnostics.tight_paired_dagger_20261122_01.eval_startup12',
        AUDIT=Path('/fixture/audit'),watch=SimpleNamespace(PROJECT=Path('/fixture/project')),prior=prior)
    m.specs=load_function('shared_capacity12.py','specs',prior=prior,WORKER=m.WORKER)
    m.startup_row=load_function('shared_capacity12.py','startup_row',math=math,Path=Path,
        MODULE=m.MODULE,AUDIT=m.AUDIT,watch=m.watch)
    return m


def test_exact_watcher_specs_preserve_other_jobs(capacity_source):
    m=capacity_source
    root=Path('/fixture/run');config=Path('/fixture/config');old=m.prior.specs(root,config);new=m.specs(root,config)
    assert len(new)==len(old) and sum(row['name']=='test' for row in new)==1
    for before,after in zip(old,new):
        assert after==dict(before,module=m.WORKER) if before['name']=='test' else after==before
    tree=ast.parse((HERE/'shared_capacity12.py').read_text())
    delegated=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='inspect' for t in n.targets))
    assert ast.unparse(delegated.value)=='prior.inspect'


def watcher_row(m, gap=False):
    return dict(utc=100,pid=7,errors=[],schedule_conflicts=[],paused=gap,
        reason='no_fresh_owned_telemetry' if gap else 'shared_capacity_available',
        active_resource_roots=[],raw_monitor_rows=[],registered_workers_excluded=[],
        external_gpu_processes=[{'pid':99}],external_test_python_processes=[{'pid':98}])


def watcher_proc(m):
    return SimpleNamespace(pid=7,is_running=lambda:True,cmdline=lambda:['python','-m',m.MODULE,'--audit',str(m.AUDIT),'--apply'],cwd=lambda:str(m.watch.PROJECT),create_time=lambda:90)


@pytest.mark.parametrize('gap',[False,True])
def test_exact_watcher_identity_allows_external_jobs_if_capacity_ready(capacity_source,gap):
    m=capacity_source
    result=m.startup_row(watcher_row(m,gap),watcher_proc(m),100,allow_gap=True)
    assert result['external_presence_is_not_veto'] and result['starting_without_owned_telemetry']==gap


@pytest.mark.parametrize('problem',['pid','command','cwd','birth','stopped','stale','errors','conflicts','paused','active_gap'])
def test_watcher_identity_or_unready_telemetry_is_rejected(capacity_source,problem):
    m=capacity_source
    row=watcher_row(m);proc=watcher_proc(m)
    if problem=='pid':proc.pid=8
    elif problem=='command':proc.cmdline=lambda:['python','-m',m.prior.MODULE,'--audit',str(m.AUDIT),'--apply']
    elif problem=='cwd':proc.cwd=lambda:'/fixture/other'
    elif problem=='birth':proc.create_time=lambda:102
    elif problem=='stopped':proc.is_running=lambda:False
    elif problem=='stale':row['utc']=90
    elif problem=='errors':row['errors']=['bad']
    elif problem=='conflicts':row['schedule_conflicts']=['conflict']
    elif problem=='paused':row.update(paused=True,reason='capacity_low')
    elif problem=='active_gap':row.update(paused=True,reason='no_fresh_owned_telemetry',active_resource_roots=['other'])
    with pytest.raises(ValueError):m.startup_row(row,proc,100,allow_gap=True)


@pytest.fixture
def registration_fixture(tmp_path):
    """Native watcher registration and worker checks against synthetic files."""
    root=tmp_path/'run';owner=root/'evaluation/test';wave=owner/'wave00';wave.mkdir(parents=True)
    job_path=tmp_path/'evaluate_test.json'
    module='outputs.diagnostics.tight_paired_dagger_20261122_01.eval_startup12'
    command=['python','-m',module,'worker','--output',str(wave)]
    job=dict(version='tight_project_job_v1',operation='evaluate',resource_root=str(owner),
        stages=[dict(entry='paired_evaluate',args=['worker','--output',str(wave)])])
    receipt=dict(pid=10,utc=90,job=copy.deepcopy(job),commands=[command])
    status=dict(stage=0,pid=11,utc=95,command=command)
    plan=dict(resource_root=str(owner),kind='autonomous',expert_permission=False)
    write(job_path,job);write(owner/'project_job_started.json',receipt)
    write(owner/'project_status.json',status);write(wave/'plan.json',plan)
    sha=lambda value:hashlib.sha256(value).hexdigest()
    binding=dict(job=str(job_path),job_sha256=sha(job_path.read_bytes()),wave_plan_sha256={str(wave):sha((wave/'plan.json').read_bytes())})
    write(owner/'registration.json',binding)
    owner_process=dict(pid=10,ppid=1,created=80,command=['python','-m',module,'project','evaluate','--job',str(job_path)],cwd=str(tmp_path))
    worker_process=dict(pid=11,ppid=10,created=91,command=command,cwd=str(tmp_path))
    processes={10:owner_process,11:worker_process}
    lookup=processes.get
    inside=load_function('resource_watch_v4.py','inside',Path=Path)
    resolved=load_function('resource_watch_v4.py','resolved',Path=Path)
    matching=load_function('resource_watch_v4.py','matching_command',Path=Path,resolved=resolved)
    born=load_function('resource_watch_v4.py','born_before_receipt',math=math)
    descendants=load_function('resource_watch_v4.py','descends',process=lookup)
    live_owner=load_function('resource_watch_v4.py','live_owner',process=lookup,born_before_receipt=born,matching_command=matching)
    active=load_function('resource_watch_v4.py','active_registration',process=lookup,Path=Path,inside=inside,read=read,live_owner=live_owner)
    worker=load_function('resource_watch_v4.py','registered_worker',process=lookup,Path=Path,inside=inside,read=read,
        born_before_receipt=born,descends=descendants,matching_command=matching,sha=sha)
    spec=dict(name='test',owner=owner,job=job_path,module=module,operation='evaluate')
    reg=active(spec,root,lookup=lookup)
    return SimpleNamespace(**locals())


def overwrite(path,value):
    Path(path).write_text(json.dumps(value))


def test_native_registration_binds_corrected_single_worker_command(registration_fixture):
    f=registration_fixture
    result=f.worker(11,[f.reg],f.root,lookup=f.lookup)
    assert result==dict(pid=11,created=91,name='test',output=str(f.wave),owner_pid=10,owner_created=80)


@pytest.mark.parametrize('mutation',['duplicate_worker','unrelated_parent','reused_owner_pid','status_pid',
    'status_command','receipt_command','stage_args','job_sha','plan_sha','plan_resource_root','binding_job','stage_bool'])
def test_native_worker_registration_rejects_ambiguous_or_unbound_identity(registration_fixture,mutation):
    f=registration_fixture
    if mutation=='duplicate_worker':f.worker_process['command']=f.command[:3]+['worker']+f.command[3:]
    elif mutation=='unrelated_parent':f.worker_process['ppid']=99
    elif mutation=='reused_owner_pid':f.processes[10]=dict(f.owner_process,created=1000)
    elif mutation=='status_pid':f.status['pid']=12
    elif mutation=='status_command':f.status['command']=['python','-m','other','worker','--output',str(f.wave)]
    elif mutation=='receipt_command':f.reg['receipt']['commands'][0]=['python','-m','other','worker','--output',str(f.wave)]
    elif mutation=='stage_args':f.reg['job']['stages'][0]['args'].insert(0,'worker')
    elif mutation=='job_sha':f.job_path.write_text(f.job_path.read_text()+' ')
    elif mutation=='plan_sha':(f.wave/'plan.json').write_text((f.wave/'plan.json').read_text()+' ')
    elif mutation=='plan_resource_root':
        f.plan['resource_root']=str(f.root);overwrite(f.wave/'plan.json',f.plan)
        f.binding['wave_plan_sha256'][str(f.wave)]=f.sha((f.wave/'plan.json').read_bytes())
    elif mutation=='binding_job':f.binding['job']=str(f.job_path.with_name('different.json'))
    elif mutation=='stage_bool':f.status['stage']=False
    overwrite(f.owner/'project_status.json',f.status);overwrite(f.owner/'registration.json',f.binding)
    assert f.worker(11,[f.reg],f.root,lookup=f.lookup) is None


@pytest.mark.parametrize('mutation',['owner_command','owner_birth','job_resource_root','started_job'])
def test_native_owner_registration_does_not_accept_wrong_live_identity_or_job(registration_fixture,mutation):
    f=registration_fixture
    if mutation=='owner_command':f.owner_process['command'].insert(3,'worker')
    elif mutation=='owner_birth':f.owner_process['created']=1000
    elif mutation=='job_resource_root':f.job['resource_root']=str(f.root);overwrite(f.job_path,f.job)
    elif mutation=='started_job':f.receipt['job']['operation']='train';overwrite(f.owner/'project_job_started.json',f.receipt)
    if mutation in ('owner_command','owner_birth'):
        assert f.active(f.spec,f.root,lookup=f.lookup) is None
    else:
        with pytest.raises(ValueError):f.active(f.spec,f.root,lookup=f.lookup)
