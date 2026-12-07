import json
from tools.tight_matched_report import cohort_summary, collect, render, training, paired_change


def test_legal_illegal_unknown_and_conditional_denominator():
    rows = [dict(identity=str(i), cohort='development', legal=True, software_complete=True,
        held12=i<2, held_near_hole60=i<1, strict_success=False, failure_stage='held_before_near60') for i in range(3)]
    rows += [dict(identity='illegal', cohort='development', legal=False, failure_stage='illegal_initialization'),
             dict(identity='missing', cohort='development', legal=None, technical_unknown=True, failure_stage='technical_unknown')]
    value = cohort_summary(rows, 'development')
    assert (value['attempts'], value['legal'], value['illegal'], value['technical_unknown']) == (5, 3, 1, 1)
    assert value['counts']['held12'] == 2 and value['held_to_near60'] == .5


def test_unstarted_report_never_claims_completion(tmp_path):
    result = collect(tmp_path); text = render(result)
    assert not result['complete'] and result['final'] is None
    assert result['training']['visual_history_a']['frontend']['state'] == 'not_started'
    assert '尚未闭合' in text and '未启动' in text


def test_eta_uses_measured_steps_not_epoch_length_or_sleep(tmp_path):
    folder = tmp_path/'run'; folder.mkdir()
    (folder/'progress.json').write_text(json.dumps(dict(updates=2, total_updates=5, remaining_updates=3)))
    (folder/'curve.jsonl').write_text('\n'.join(json.dumps(dict(step_seconds=v, pacing_seconds=100)) for v in (2,4))+'\n{"incomplete":')
    result = training(tmp_path, 'run', 'frontend')
    assert result['rolling_seconds_per_update'] == 3
    assert result['estimated_compute_seconds'] == 9
    assert result['state'] == 'incomplete'


def test_pairing_keeps_lost_successes_and_excludes_illegal():
    def row(i, success, legal=True):
        return dict(identity=str(i), cohort='development', legal=legal, software_complete=True,
                    strict_success=success, failure_stage='success' if success else 'near60_before_15mm')
    before = dict(episodes=[row(1, True), row(2, False), row(3, True, False)])
    after = dict(episodes=[row(1, False), row(2, True), row(3, False, False)])
    result = paired_change(before, after)
    assert result['legal_pairs'] == 2 and result['lost'] == ['1'] and result['gained'] == ['2']
