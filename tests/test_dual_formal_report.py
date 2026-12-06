import json
import pytest
from tools.tight_formal_report import curve_summary, evaluation_summary, read_lines, build_report, render


def test_replayed_updates_do_not_increase_age_or_mix_cold_speed():
    rows=[dict(updates=1,epoch=0,step_seconds=10),dict(updates=2,epoch=1,step_seconds=2),dict(updates=2,epoch=1,step_seconds=3,pacing_seconds=1)]
    s=curve_summary(rows,10)
    assert s['updates']==2 and s['replayed_log_rows']==1
    assert s['warm_measurement'] and s['recent_seconds_per_update']==4
    assert s['remaining_compute_seconds']==32


def test_partial_last_jsonl_record_only(tmp_path):
    p=tmp_path/'curve.jsonl';p.write_text('{"updates":1}\n{"upd')
    assert read_lines(p)==[{'updates':1}]
    p.write_text('{"upd\n')
    with pytest.raises(json.JSONDecodeError):read_lines(p)


def test_completion_requires_registration_and_actual_native_terminals():
    specs=[dict(identity=str(i)) for i in range(12)]
    rows=[dict(identity=str(i),legal=True,software_complete=True,terminal=dict(truncated=True)) for i in range(12)]
    r=dict(software_complete=True,complete_native_episodes=True,registration=dict(specifications=specs),episodes=rows)
    assert evaluation_summary(r)['complete']
    rows[0]['terminal']={}
    assert not evaluation_summary(r)['complete']
    rows[0]=dict(identity='0',legal=False,software_complete=True)
    assert evaluation_summary(r)['complete']
    rows[-1]['identity']='0'
    assert not evaluation_summary(r)['complete']


def test_owner_complete_flag_cannot_claim_untrained_methods(tmp_path):
    out=tmp_path/'outputs/formal_20261206';out.mkdir(parents=True)
    (out/'status.json').write_text(json.dumps(dict(state='complete')))
    report=build_report(tmp_path,out)
    assert report['state']=='incomplete'
    assert all(s['state']=='not_started' for s in report['stages'].values())
    assert '未测' in render(report)


def test_missing_execution_evidence_is_unknown_not_infinity():
    r=dict(episodes=[dict(identity='x',legal=True,software_complete=True)])
    s=evaluation_summary(r)
    assert not s['execution_verified']
    assert all(v is None for v in s['execution_errors'].values())
    json.dumps(s,allow_nan=False)


def test_resource_averages_use_elapsed_intervals_and_ignore_long_gaps():
    from tools.tight_formal_report import resource_summary
    rows=[dict(utc=0,utilization_percent=30,task='train'),dict(utc=10,utilization_percent=90,task='train'),dict(utc=40,utilization_percent=10,task='eval'),dict(utc=200,utilization_percent=100,task='eval')]
    result=resource_summary(rows)
    assert result['sampled_seconds']==40
    assert result['time_weighted_gpu_percent']==75
    assert result['by_task']['train']['weighted_gpu_percent']==75
    assert 'eval' not in result['by_task']
