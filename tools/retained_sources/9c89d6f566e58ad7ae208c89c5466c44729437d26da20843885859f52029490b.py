"""Tiny /tmp fixtures only; never open current model payloads or activate dedup."""
import importlib.util
import json
import os
from pathlib import Path

import pytest

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('closed_dp_dedup08_tested',HERE/'dedup_closed_main_dp08.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def pair(tmp_path):
    best,last=tmp_path/'best.pt',tmp_path/'last.pt'
    best.write_bytes(b'tiny identical fixture');last.write_bytes(best.read_bytes())
    return dict(role='A',best=str(best),last=str(last),before_best=m.checkpoint_stat(best),
        before_last=m.checkpoint_stat(last),checkpoint_sha256='synthetic-only',
        potential_reclaimed_allocated_bytes=last.stat().st_blocks*512)


def test_atomic_alias_replacement_retains_best_inode_and_exact_fixture_bytes(tmp_path):
    row=pair(tmp_path);before=Path(row['best']).read_bytes()
    result=m.replace_alias(row,lambda:None)
    best,last=Path(row['best']),Path(row['last'])
    assert best.stat().st_ino==row['before_best']['ino']==last.stat().st_ino
    assert best.read_bytes()==last.read_bytes()==before and best.stat().st_nlink==2
    assert result['only_last_path_replaced'] is True and result['checkpoint_payload_reads']==0
    assert not list(tmp_path.glob('*.partial'))


def test_stat_change_rejects_before_any_link_or_alias_replace(tmp_path):
    row=pair(tmp_path);Path(row['last']).write_bytes(b'changed fixture')
    with pytest.raises(ValueError,match='changed before replacement'):m.replace_alias(row,lambda:None)
    assert Path(row['best']).stat().st_ino!=Path(row['last']).stat().st_ino
    assert Path(row['last']).read_bytes()==b'changed fixture'


def test_reader_request_after_temporary_link_aborts_without_replacing_last(tmp_path):
    row=pair(tmp_path);calls=[]
    def check():
        calls.append(1)
        if len(calls)==2:raise ValueError('reader requested')
    with pytest.raises(ValueError,match='reader requested'):m.replace_alias(row,check)
    assert Path(row['last']).stat().st_ino==row['before_last']['ino']
    assert Path(row['best']).stat().st_nlink==1
    assert not list(tmp_path.glob('*.partial'))


def test_final_binding_paths_and_selected_tables_are_detected(tmp_path):
    assert m.forbidden_stat_bindings(tmp_path)==[]
    (tmp_path/'FINAL_RECOVERY07_BINDINGS.json').write_text('{}')
    child=tmp_path/'selected_ledgers_actual07';child.mkdir();(child/'extraction_status.json').write_text('{}')
    paths=m.forbidden_stat_bindings(tmp_path)
    assert len(paths)==2 and str(tmp_path/'FINAL_RECOVERY07_BINDINGS.json') in paths


def test_existing_reader_causes_exclusive_kernel_lease_refusal(tmp_path):
    row=pair(tmp_path)
    with Path(row['best']).open('rb'):
        with pytest.raises(OSError):
            with m.exclusive_sources([row['best']]):pytest.fail('Lease must refuse another open descriptor')


def test_four_leases_are_closed_and_no_fixture_payload_reads_needed(tmp_path):
    a=tmp_path/'A';b=tmp_path/'B';a.mkdir();b.mkdir();rows=[pair(a),pair(b)]
    paths=[r[k] for r in rows for k in ('best','last')]
    with m.exclusive_sources(paths) as (fds,check):
        assert len(fds)==4;check()
        for fd in fds:assert os.fstat(fd).st_size==len(b'tiny identical fixture')
    for fd in fds:
        with pytest.raises(OSError):os.fstat(fd)


def test_apply_requires_root_review_before_current_models_or_output(tmp_path):
    audit=tmp_path/'audit';audit.mkdir();root=tmp_path/'root';root.mkdir()
    plan=audit/m.PLAN_NAME;review=audit/'root_review.json';output=audit/'attempt.json'
    plan.write_text('{}');review.write_text(json.dumps(dict(status='unreviewed')))
    with pytest.raises(ValueError,match='Root-reviewed'):
        m.apply(plan,review,output,root=root,audit=audit)
    assert not output.exists()
