"""Exercise the actual owner subprocess lifecycle without using a GPU."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import tight_matched_ab as scheduler


@pytest.fixture
def owner(tmp_path,monkeypatch):
    monkeypatch.setattr(scheduler,'ROOT',tmp_path)
    monkeypatch.setattr(scheduler,'OUT',tmp_path/'outputs/matched')
    monkeypatch.setattr(scheduler,'path',lambda value:tmp_path/value)
    (tmp_path/'configs').mkdir()
    (tmp_path/'configs/matched_ab_research.json').write_text('{}')
    instance=scheduler.Owner()
    yield instance
    if instance.child and instance.child.poll() is None:
        instance.child.terminate();instance.child.wait(timeout=5)
    instance.lock.close()


@pytest.mark.parametrize('gpu',[True,False])
def test_real_child_telemetry_and_durable_completion(owner,monkeypatch,gpu):
    telemetry=[];waits=[]
    monkeypatch.setattr(owner,'wait_resource',lambda:waits.append(True))
    def sample():
        telemetry.append(True)
        return {'utilization_percent':0}
    monkeypatch.setattr(scheduler,'gpu_snapshot',sample)
    # stdlib child runs through the exact production Popen/wait/status loop.
    owner.run('real_child','timeit',['-n','1','-r','1','pass'],gpu=gpu)
    state=json.loads((scheduler.OUT/'status.json').read_text())
    history=json.loads((scheduler.OUT/'stages.json').read_text())
    assert telemetry and len(waits)==int(gpu)
    assert state['state']=='stage_complete' and state['child_pid'] is None
    assert state['gpu']['utilization_percent']==0 and state['returncode']==0
    assert history[-1]['task']=='real_child' and history[-1]['returncode']==0
    assert owner.child is None


def test_fast_child_exit_before_identity_is_safe(owner,monkeypatch):
    monkeypatch.setattr(scheduler,'process_identity',lambda pid:None)
    monkeypatch.setattr(scheduler,'gpu_snapshot',lambda:{})
    owner.run('fast_child','timeit',['-n','1','-r','1','pass'],gpu=False)
    assert owner.state['state']=='stage_complete'


def test_child_failure_is_durable_and_not_retried(owner,monkeypatch):
    monkeypatch.setattr(scheduler,'gpu_snapshot',lambda:{})
    with pytest.raises(RuntimeError,match='failed'):
        owner.run('bad_child','timeit',['--invalid-option'],gpu=False)
    assert owner.state['state']=='engineering_failure'
    assert owner.state['child_pid'] is None and len(owner.history)==1
    assert json.loads((scheduler.OUT/'stages.json').read_text())[0]['returncode']!=0


@pytest.mark.parametrize('project,script',[
    ('fingereye_transfer_fix_20261205','priority_queue.py'),
    ('fingereye_transfer_fix_20261205','run_grasp.py'),
    ('fingereye_transfer_fix_20261205','sim_backend.py'),
    ('grasp_small_obj/FingerEyeLab','sim_backend.py'),
])
def test_external_script_paths_and_python_options(project,script):
    directory=scheduler.ROOT.parent/project
    for flags in ([],['-u'],['-X','faulthandler']):
        assert scheduler.is_cross_hand_command(['/usr/bin/python3',*flags,str(directory/script)],'/tmp')
    assert scheduler.is_cross_hand_command(['python','-u',script],str(directory))


@pytest.mark.parametrize('prefix',[['bash','-lc'],['python','-c'],['python','-m'],['python','other.py','--output']])
def test_script_names_inside_arguments_do_not_block(prefix):
    script=scheduler.ROOT.parent/'fingereye_transfer_fix_20261205/sim_backend.py'
    assert not scheduler.is_cross_hand_command([*prefix,str(script)],str(scheduler.ROOT))


def test_external_wait_holds_until_last_process_exits(owner,monkeypatch):
    snapshots=iter([[{'pid':1},{'pid':2}],[{'pid':2}],[]]);sleeps=[]
    monkeypatch.setattr(scheduler,'external_work',lambda:next(snapshots))
    monkeypatch.setattr(scheduler.time,'sleep',lambda seconds:sleeps.append(seconds))
    owner.wait_resource()
    assert sleeps==[30,30] and owner.state['external']==[]


def test_second_owner_cannot_overlap(owner):
    with pytest.raises(BlockingIOError):scheduler.Owner()


def test_concurrent_policy_starts_child_with_external_worker(owner,monkeypatch):
    owner.plan['external_gpu_policy']='concurrent'
    external=[{'pid':123,'command':'cross-hand worker'}]
    monkeypatch.setattr(scheduler,'external_work',lambda:external)
    monkeypatch.setattr(scheduler,'gpu_snapshot',lambda:{'memory_mib':5000})
    def forbidden_sleep(seconds):raise AssertionError('Concurrent policy must not wait')
    monkeypatch.setattr(scheduler,'time',SimpleNamespace(time=scheduler.time.time,sleep=forbidden_sleep))
    owner.run('concurrent_child','timeit',['-n','1','-r','1','pass'])
    assert owner.state['resource_policy']=='concurrent'
    assert owner.state['external']==external and owner.history[-1]['returncode']==0


def test_unknown_resource_policy_fails_closed(owner):
    owner.plan['external_gpu_policy']='typo'
    with pytest.raises(ValueError,match='external_gpu_policy'):owner.wait_resource()
