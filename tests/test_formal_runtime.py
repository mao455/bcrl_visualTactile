import json
import pytest
from visuotactile.formal_runtime import PacingController
from tools import tight_formal as m


def test_pacing_uses_average_and_only_changes_runtime(tmp_path):
    p=tmp_path/'policy.json';p.write_text(json.dumps(dict(version='tight_runtime_pacing_v1',target_utilization=[87,93])))
    c=PacingController(p)
    for _ in range(30):c.observe(100)
    assert 0<c.update(1)['idle_ratio']<.2
    previous=c.idle
    for _ in range(30):c.observe(90)
    assert c.update(2)['idle_ratio']==previous
    for _ in range(30):c.observe(20)
    assert c.update(3)['idle_ratio']==0
    assert c.update(3)['samples']==30


def test_pacing_rejects_invalid_policy_and_samples(tmp_path):
    p=tmp_path/'policy.json';p.write_text(json.dumps(dict(version='tight_runtime_pacing_v1',target_utilization=[101,102])))
    c=PacingController(p)
    for x in (None,float('nan'),-1,101):c.observe(x)
    assert not c.samples
    with pytest.raises(ValueError):c.update(1)


def test_adoption_requires_exact_birth_command_and_task(monkeypatch):
    status=dict(task='implicitrdp_fp_frontend_train_to_0200',child_pid=99,child_start_tick=25)
    live=dict(pid=99,start_tick=25,cwd=str(m.ROOT),command='python -m tools.tight_project train --method implicitrdp_fp --stage frontend --max-updates 40900 ')
    monkeypatch.setattr(m,'process_identity',lambda pid:live)
    assert m.adoption_spec(status)[:3]==('implicitrdp_fp','frontend',200)
    for key,value in [('start_tick',26),('cwd','/other'),('command','python -m tools.other train')]:
        old=live[key];live[key]=value
        with pytest.raises(ValueError):m.adoption_spec(status)
        live[key]=old
    status['task']='implicitrdp_fp_frontend_eval_0200'
    with pytest.raises(ValueError):m.adoption_spec(status)


def test_adopted_unknown_exit_needs_exact_durable_completion(monkeypatch):
    monkeypatch.setattr(m,'checkpoint',lambda c,stage:dict(updates=81799))
    assert not m.verify_adopted_completion(dict(output='outputs/implicitrdp_fp'),'frontend',200,409)
    monkeypatch.setattr(m,'checkpoint',lambda c,stage:dict(updates=81800))
    monkeypatch.setattr(m,'milestone_metadata',lambda file:None)
    with pytest.raises(ValueError,match='durable'):m.verify_adopted_completion(dict(output='outputs/implicitrdp_fp'),'frontend',200,409)
    monkeypatch.setattr(m,'identity',lambda c,stage:{'expected':True})
    monkeypatch.setattr(m,'milestone_metadata',lambda file:dict(epoch=200,updates=81800,identity={'expected':True}))
    assert m.verify_adopted_completion(dict(output='outputs/implicitrdp_fp'),'frontend',200,409)
