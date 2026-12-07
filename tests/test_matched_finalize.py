import pytest
from visuotactile import dual_data
from tools import tight_matched_finalize as finalizer


def test_cleanup_only_owned_successful_logs(tmp_path,monkeypatch):
    out=tmp_path/'outputs/matched_ab_20261207';out.mkdir(parents=True)
    monkeypatch.setattr(finalizer,'ROOT',tmp_path);monkeypatch.setattr(finalizer,'OUT',out)
    monkeypatch.setattr(dual_data,'ROOT',tmp_path)
    (out/'train.log').write_text('duplicate of scientific curve')
    (out/'failed.log').write_text('necessary engineering failure')
    (out/'result.json').write_text('scientific result')
    def item(name,code=0):return dict(task=name,module='tools.tight_project',returncode=code,log=str((out/(name+'.log')).relative_to(tmp_path)))
    removed=finalizer.cleanup_logs([item('train'),item('failed',1)])
    assert len(removed)==1 and not (out/'train.log').exists()
    assert (out/'failed.log').exists() and (out/'result.json').exists()
    bad=item('train');bad['log']=str((out/'result.json').relative_to(tmp_path))
    with pytest.raises(ValueError,match='Unowned'):finalizer.cleanup_logs([bad])


def test_cleanup_rejects_symlinks_and_keeps_any_failed_attempt(tmp_path,monkeypatch):
    out=tmp_path/'outputs/matched_ab_20261207';out.mkdir(parents=True)
    monkeypatch.setattr(finalizer,'ROOT',tmp_path);monkeypatch.setattr(finalizer,'OUT',out)
    monkeypatch.setattr(dual_data,'ROOT',tmp_path)
    source=tmp_path/'source.h5';source.write_bytes(b'unique raw source')
    (out/'train.log').symlink_to(source)
    row=dict(task='train',module='tools.tight_project',returncode=0,log='outputs/matched_ab_20261207/train.log')
    with pytest.raises(ValueError,match='Unowned'):finalizer.cleanup_logs([row])
    assert source.read_bytes()==b'unique raw source'
    (out/'train.log').unlink();(out/'train.log').write_text('failed attempt plus successful recovery')
    assert finalizer.cleanup_logs([dict(row,returncode=1),row])==[]
    assert (out/'train.log').exists()
