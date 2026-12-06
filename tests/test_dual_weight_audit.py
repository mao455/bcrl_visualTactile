from types import SimpleNamespace
import torch
import pytest
from tools import tight_weight_audit as audit


def test_actual_fp_missing_next_force_and_masked_source_have_zero_weight(tmp_path,monkeypatch):
    m=torch.tensor([False,True,True,True,True])
    fv=torch.ones(5,15,dtype=torch.bool);fv[3,2]=False
    d=dict(supervision_mask=m,force_valid=fv)
    expected=torch.cat((fv[1:],torch.zeros_like(fv[:1])))&m[:,None]
    pool=SimpleNamespace(ids=lambda split:['x'],trajectory=lambda i:SimpleNamespace(data=d))
    monkeypatch.setattr(audit,'Pool',lambda manifest:pool)
    e=dict(first_slot=m.long(),action_coefficient=m.double()/100,force_coefficient=expected.double()/100)
    saved=dict(identity=dict(config=dict(method='implicitrdp_fp',manifest='unused'),stage='frontend'),epoch=1,position=0,updates=1,exposure={'x':e})
    file=tmp_path/'checkpoint.pt';torch.save(saved,file)
    result=audit.actual_checkpoint(file)
    assert result['source_actions']==4 and result['minimum_first_slot_visits']==1
    assert result['future_force_channel_sum_update_coefficient']['channels']==44
    assert result['invalid_source_and_missing_force_coefficient']==0
    e['force_coefficient'][2,2]=.01;torch.save(saved,file)
    with pytest.raises(ValueError,match='missing future force'):audit.actual_fp_checkpoint(file)
