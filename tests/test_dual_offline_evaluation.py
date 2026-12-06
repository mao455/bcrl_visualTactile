import torch
from visuotactile.dual_offline_evaluation import horizon_labels,score_prediction
from visuotactile.implicitrdp_fp.data import sample


def record(n=20):
    return dict(u=torch.arange(n)[:,None].expand(n,29).float(),supervision_mask=torch.ones(n,dtype=torch.bool),control_segment=torch.zeros(n,dtype=torch.long))


def metrics():
    return dict(full_h_error2=0.,full_h_channels=0,execution_error2=0.,execution_channels=0)


def test_masked_refresh_scores_actual_k_slots_without_resetting_cursor():
    d=record();d['supervision_mask'][:5]=False;d['control_segment'][5:]=1
    m=metrics()
    for r in range(0,20,3):
        pred=(r+torch.arange(12))[:,None].expand(12,29).float()
        for j in range(min(3,20-r)):score_prediction(m,d,pred,r,r+j,offset=0,full_h=j==0)
    assert m['execution_channels']==15*29 and m['execution_error2']==0
    assert m['full_h_error2']==0
    assert not horizon_labels(d,3,12)[1].any()


def test_fp_slot_zero_tail_and_invalid_current_excluded():
    d=record(8);d['supervision_mask'][2:5]=False;d['control_segment'][5:]=2
    m=metrics()
    for r in (0,6):
        pred=(r-1+torch.arange(16))[:,None].expand(16,29).float()
        pred[0]=999 # slot zero is never a real-time prediction
        for j in range(min(6,8-r)):score_prediction(m,d,pred,r,r+j,offset=-1,full_h=True)
    assert m['execution_channels']==5*29 and m['execution_error2']==0
    assert m['full_h_error2']==0
    assert horizon_labels(d,0,16,-1)[1].nonzero().flatten().tolist()==[1,2]


def test_full_horizon_does_not_cross_gap_or_segment():
    d=record();d['supervision_mask'][7]=False;d['control_segment'][10:]=2
    assert horizon_labels(d,5,12)[1].nonzero().flatten().tolist()==[0,1]
    assert horizon_labels(d,8,12)[1].nonzero().flatten().tolist()==[0,1]


def test_fp_inference_sample_works_in_prefix_and_has_no_labels_or_future_force():
    class Trajectory:
        def __len__(self):return 8
        def rgb(self,index):return torch.zeros(len(index),3,3,2,2,dtype=torch.uint8)
    t=Trajectory();t.data=record(8);t.data['supervision_mask'][:5]=False
    t.data.update(q=torch.zeros(8,29),force=torch.arange(8)[:,None].expand(8,15).float(),force_valid=torch.ones(8,15,dtype=torch.bool),camera_valid=torch.ones(8,3,dtype=torch.bool))
    first=sample(t,0,known_until=2,supervise=False)
    t.data['force'][3:]+=1000
    second=sample(t,0,known_until=2,supervise=False)
    assert 'target' not in first and 'target_valid' not in first
    assert torch.equal(first['force'],second['force'])
    assert not first['force_valid'][4:].any()
    assert not first['slow_valid'][0]
