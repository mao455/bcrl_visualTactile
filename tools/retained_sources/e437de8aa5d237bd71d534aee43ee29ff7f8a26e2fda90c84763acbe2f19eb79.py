"""Independent CPU fixtures; only temporary files and fake process records."""
import json
from pathlib import Path
import pytest
from outputs.diagnostics.tight_paired_dagger_20261122_01 import shared_capacity15 as w


def put(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def identity(tmp_path,monkeypatch):
    root=tmp_path/'run';audit=tmp_path/'audit';owner=root/'owners/test_continuation15'
    test=root/'evaluation/test';wave=test/'wave17'
    for name in ('REGISTRY','REVIEW','JOB'):
        monkeypatch.setattr(w.fragment,name,audit/(name+'.json'))
    command=['python','-m',w.fragment.MODULE,'worker','--output',str(wave)]
    job=dict(stages=[dict(entry='paired_evaluate_continuation15',args=['worker','--output',str(wave)])])
    put(w.fragment.JOB,job)
    put(wave/'plan.json',dict(resource_root=str(test),pairs={'four':'frozen'}))
    put(test/'registration.json',dict(wave_plan_sha256={str(wave):w.fragment.digest(wave/'plan.json')}))
    binding=dict(job_sha256=w.fragment.digest(w.fragment.JOB),eligible_indices=[17],
        frozen_pairs={'four':'frozen'},original13_registry_sha256='original13',
        original_test_registration_sha256=w.fragment.digest(test/'registration.json'))
    put(w.fragment.REGISTRY,binding)
    put(w.fragment.REVIEW,dict(status='source_and_actual_missing47_review_passed_inactive',
        registration_sha256=w.fragment.digest(w.fragment.REGISTRY)))
    put(owner/'project_status.json',dict(stage=0,pid=202,utc=300,command=command))
    put(owner/'dispatches/wave17.json',dict(pid=202,index=17,dispatch_attempt=1,
        registration_sha256=w.fragment.digest(w.fragment.REGISTRY),original13_registration_sha256='original13',
        plan_sha256=w.fragment.digest(wave/'plan.json')))
    processes={101:dict(pid=101,ppid=1,created=200,command=[],cwd=str(tmp_path)),
               202:dict(pid=202,ppid=101,created=299,command=command,cwd=str(tmp_path))}
    reg=dict(spec=w.exact_spec(root),job=job,receipt=dict(job=job,commands=[command]),owner_process=processes[101])
    monkeypatch.setattr(w.base.identity,'registered_worker',lambda *a,**k:None)
    return root,owner,wave,processes,reg


def test_exact_new_owner_worker_is_excluded_from_external_scan(identity):
    root,owner,wave,processes,reg=identity
    result=w.registered_worker(202,[reg],root,lookup=processes.get)
    assert result['name']=='test_continuation15'
    assert result['owner_pid']==101 and result['output']==str(wave)


@pytest.mark.parametrize('mutation',['old_module','wrong_parent','reused_owner_pid','old_registry','wrong_stage_entry'])
def test_near_matching_workers_never_gain_ownership(identity,mutation):
    root,owner,wave,processes,reg=identity
    if mutation=='old_module':processes[202]['command'][2]='outputs.diagnostics.tight_paired_dagger_20261122_01.run_test_admission14'
    elif mutation=='wrong_parent':processes[202]['ppid']=999
    elif mutation=='reused_owner_pid':
        reg['owner_process']=dict(processes[101],created=199)
    elif mutation=='old_registry':
        fence=json.loads((owner/'dispatches/wave17.json').read_text())
        fence['registration_sha256']='old14';put(owner/'dispatches/wave17.json',fence)
    else:reg['job']['stages'][0]['entry']='paired_evaluate_fragment13'
    assert w.registered_worker(202,[reg],root,lookup=processes.get) is None


def test_exit_receipt_write_failure_still_reaps_monitor(tmp_path,monkeypatch):
    from outputs.diagnostics.tight_paired_dagger_20261122_01 import test_run_test_continuation15 as author
    from outputs.diagnostics.tight_paired_dagger_20261122_01 import run_test_continuation15 as m
    env=author.env.__wrapped__(tmp_path,monkeypatch)
    job,events,children=author.queue_fixture(env,monkeypatch,[0])
    def failed_receipt(*args,**kwargs):
        raise OSError('synthetic receipt storage failure')
    monkeypatch.setattr(m,'record_stage_exit',failed_receipt)
    with pytest.raises(OSError,match='synthetic receipt storage failure'):
        m.execute_queue(job)
    assert ('reaped','monitor') in events
