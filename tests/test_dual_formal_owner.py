import os
from pathlib import Path
import pytest
from tools.tight_formal import Owner,process_identity,require_child_exited,verify_evaluation


def test_process_birth_identity_and_dead_pid():
    assert process_identity(os.getpid())['start_tick']>0
    assert process_identity(999999999) is None


def test_orphan_child_blocks_duplicate_owner(monkeypatch):
    from tools import tight_formal as m
    live=dict(pid=99,start_tick=25,command='python -m tools.tight_project train ',cwd=str(m.ROOT))
    monkeypatch.setattr(m,'process_identity',lambda pid:live)
    with pytest.raises(RuntimeError,match='still running'):require_child_exited(dict(child_pid=99,child_start_tick=25))
    require_child_exited(dict(child_pid=99,child_start_tick=24))
    live['cwd']='/other/project';require_child_exited(dict(child_pid=99))


def test_duplicate_lock_does_not_truncate_live_owner(tmp_path):
    first=Owner(tmp_path);file=tmp_path/'owner.lock';before=file.read_text()
    with pytest.raises(BlockingIOError):Owner(tmp_path)
    assert file.read_text()==before
    first.lock.close()


def test_evaluation_flags_alone_cannot_skip_checkpoint_binding(tmp_path):
    r=dict(software_complete=True,complete_native_episodes=True)
    assert not verify_evaluation(r,tmp_path/'missing.pt')


def test_offline_receipt_flag_cannot_start_training():
    from tools.tight_dual import main
    with pytest.raises(SystemExit) as error:
        main(['train','--method','implicitrdp_fp','--metrics-output','outputs/unwanted.json'])
    assert error.value.code==2


def test_nominal_source_must_be_exact_final_ema(tmp_path):
    import torch
    from tools.tight_formal import verify_final_ema
    value=dict(identity={'config':{'method':'visual_history_b'}},epoch=60,updates=3780,ema={'weight':torch.tensor([1.])})
    torch.save(value,tmp_path/'frontend.pt');torch.save(value,tmp_path/'frontend_epoch_0060.pt')
    config=dict(output=str(tmp_path),epochs=60)
    assert verify_final_ema(config)['maximum_difference']==0
    value['ema']['weight']+=1;torch.save(value,tmp_path/'frontend.pt')
    with pytest.raises(ValueError,match='EMA differs'):verify_final_ema(config)
