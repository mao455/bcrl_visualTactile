import math
import torch
from visuotactile.dual_temporal import overlap_weights,action_windows,masked_group_mse


def test_global_source_weight_with_unequal_lengths_tail_and_microbatches():
    sizes=[7,19,41];total=sum(sizes);steps=2
    for micro in (1,4,16):
        source=[]
        for n in sizes:
            r=dict(time=torch.arange(n+9),u=torch.zeros(n+9,29),supervision_mask=torch.arange(n+9)>=9,control_segment=torch.zeros(n+9,dtype=torch.long))
            a,w,c=overlap_weights(r,12);values=torch.randn(n+9,29,requires_grad=True)
            for j in range(0,len(a),micro):
                _,valid,ix=action_windows(r,a[j:j+micro],12);weight=w[j:j+micro];prediction=values[ix.clamp_max(n+8)]
                loss=masked_group_mse(prediction,torch.zeros_like(prediction),valid,weight)
                (loss*weight.sum()*steps/total).backward()
            expected=values.detach()*torch.tensor([1/7]*7+[1/22]*22)*steps/total
            torch.testing.assert_close(values.grad[9:],expected[9:],atol=1e-7,rtol=1e-6)
            assert not values.grad[:9].any()


def test_condition_gradient_accumulation_matches_repeated_graph_backward():
    torch.manual_seed(19);encoder=torch.nn.Linear(5,7);head=torch.nn.Linear(7,3)
    x=torch.randn(21,5);target=torch.randn(21,3);outputs=encoder(x)
    for s in range(0,21,4):((head(outputs[s:s+4])-target[s:s+4]).square().sum()/63).backward(retain_graph=s+4<21)
    grads=[p.grad.clone() for p in list(encoder.parameters())+list(head.parameters())]
    encoder.zero_grad();head.zero_grad();outputs=encoder(x);leaf=outputs.detach().requires_grad_()
    for s in range(0,21,4):((head(leaf[s:s+4])-target[s:s+4]).square().sum()/63).backward()
    outputs.backward(leaf.grad)
    for p,g in zip(list(encoder.parameters())+list(head.parameters()),grads):torch.testing.assert_close(p.grad,g,rtol=1e-6,atol=1e-7)


def test_b_batched_encode_matches_stream_and_gradient():
    from visuotactile.visual_history_b import VisualHistoryPolicy
    torch.manual_seed(71);m=VisualHistoryPolicy().train();n=14
    r=dict(robot=torch.randn(n,178),time=torch.arange(n,dtype=torch.float64)/60)
    f=dict(patches=torch.randn(n,3,384,18,32).half(),depth=torch.randn(n,3,2,18,32),time=r['time'][:,None].expand(-1,3),valid=torch.ones(n,3,dtype=torch.bool))
    f['valid'][:2]=False
    a,back,_=m.encode_reference(r,f);a.square().mean().backward();grads={k:p.grad.clone() for k,p in m.named_parameters() if p.grad is not None};m.zero_grad()
    b,rear,_=m.encode(r,f);b.square().mean().backward()
    torch.testing.assert_close(a,b,rtol=3e-5,atol=2e-6);torch.testing.assert_close(back,rear,rtol=3e-5,atol=2e-6)
    for k,p in m.named_parameters():
        if k in grads:torch.testing.assert_close(p.grad,grads[k],rtol=2e-4,atol=2e-7)


def test_encode_prefix_with_longer_cache():
    from visuotactile.visual_history_b import VisualHistoryPolicy
    m=VisualHistoryPolicy().eval();n=16
    r=dict(robot=torch.randn(n,178),time=torch.arange(n,dtype=torch.float64)/60)
    f=dict(patches=torch.randn(n,3,384,18,32).half(),depth=torch.randn(n,3,2,18,32),time=r['time'][:,None].expand(-1,3),valid=torch.ones(n,3,dtype=torch.bool))
    with torch.no_grad():
        a,_,_=m.encode(r,f,stop=14);b,_,_=m.encode_reference(r,f,stop=14)
    torch.testing.assert_close(a,b,atol=2e-6,rtol=3e-5)
