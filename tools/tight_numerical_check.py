"""Real raw-data parity for mathematically equivalent performance changes."""
import argparse,json,time,gc
import torch
from visuotactile.dual_data import Pool
from visuotactile.dual_training import load_config,make_model,move


def main():
    p=argparse.ArgumentParser();p.add_argument('--method',required=True);a=p.parse_args();torch.manual_seed(617)
    pool=Pool();tr=pool.trajectory(pool.ids('train')[0]);m=make_model(load_config(f'configs/{a.method}.json')).cuda()
    if a.method=='implicitrdp_fp':
        from visuotactile.implicitrdp_fp.data import sample,collate
        b=collate([sample(tr,t) for t in range(64)],'cuda');m.eval();m.fast.rnn.train()
        target=torch.where(b['target_valid'],b['target']*m.output_scale+m.output_offset,0.);noise=torch.randn_like(target);ts=torch.arange(64,device='cuda')%100
        noisy=m.scheduler.add_noise(target,noise,ts);truth=m.scheduler.get_velocity(target,noise,ts);mass=b['target_valid'].sum()
        full=m(noisy,ts,b);((full-truth).square()*b['target_valid']).sum().div(mass).backward()
        expected=full.detach().cpu();grads={k:p.grad.cpu().clone() for k,p in m.named_parameters() if p.grad is not None};m.zero_grad(set_to_none=True);del full
        predictions=[]
        for start in range(0,64,2):
            short={k:v[start:start+2] for k,v in b.items()};out=m(noisy[start:start+2],ts[start:start+2],short)
            ((out-truth[start:start+2]).square()*short['target_valid']).sum().div(mass).backward();predictions.append(out.detach().cpu())
        actual=torch.cat(predictions);delta=float((actual-expected).abs().max());gradient_delta=0.
        torch.testing.assert_close(actual,expected,atol=1e-4,rtol=2e-4)
        for k,p in m.named_parameters():
            if k in grads:
                gradient_delta=max(gradient_delta,float((p.grad.cpu()-grads[k]).abs().max()))
                torch.testing.assert_close(p.grad.cpu(),grads[k],atol=5e-5,rtol=5e-4)
        result=dict(prediction_max_abs=delta,prediction_relative_l2=float((actual-expected).norm()/expected.norm()),gradient_max_abs=gradient_delta,comparison='64 vs 2 with identical noisy inputs and timesteps; dropout and augmentation disabled only for deterministic parity; formal both enabled')
    else:
        from visuotactile.visual_history_b.features import load_or_build
        from visuotactile.models.native_vision import NativeDinoSpatial
        dino=NativeDinoSpatial().cuda().eval();rgb=tr.rgb([0,1]).cuda()
        with torch.no_grad():single=torch.stack([dino(v) for v in rgb]);pair=dino.forward_lanes(rgb)
        torch.testing.assert_close(single,pair,atol=.002,rtol=.002)
        features=move(load_or_build(tr,'outputs/profiling/parity_features','cuda',dino=dino,limit=14),'cuda');d=move(tr.data,'cuda');m.train()
        reference,rear,_=m.encode_reference(d,features,stop=14);reference.square().mean().backward();grads={k:p.grad.clone() for k,p in m.named_parameters() if p.grad is not None};m.zero_grad(set_to_none=True)
        current,back,_=m.encode(d,features,stop=14);current.square().mean().backward()
        torch.testing.assert_close(reference,current,atol=1e-4,rtol=2e-4);torch.testing.assert_close(rear,back,atol=1e-4,rtol=2e-4)
        gd=0.
        for k,p in m.named_parameters():
            if k in grads:
                gd=max(gd,float((p.grad-grads[k]).abs().max()));torch.testing.assert_close(p.grad,grads[k],atol=2e-6,rtol=5e-4)
        result=dict(dino_max_abs=float((single-pair).abs().max()),condition_max_abs=float((reference-current).abs().max()),gradient_max_abs=gd)
    print(json.dumps(dict(method=a.method,source=tr.identity,passed=True,**result)),flush=True)

if __name__=='__main__':main()
