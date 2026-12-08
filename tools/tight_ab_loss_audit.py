"""Fixed real examples: A loss gradients at normalized denoiser outputs.

No optimization or coefficient calibration. These local gradients do not equal
whole-network parameter-gradient ratios, nor establish a closed-loop benefit.
"""
import argparse,json
import torch
from visuotactile.dual_data import Pool,sha256
from visuotactile.dual_training import load_config,load_frontend,move
from visuotactile.dual_temporal import overlap_weights,action_windows,masked_group_mse
from visuotactile.visual_history_b.features import load_or_build
from visuotactile.visual_history_a.objective import ReachedObjective,slice_context


def audit(config='configs/visual_history_a.json',device='cuda'):
    c=load_config(config);pool=Pool(c['manifest']);tr=pool.trajectory(pool.ids('train')[0])
    model,weight_sha=load_frontend(c,device=device);objective=ReachedObjective(tr.metadata,c['loss'])
    anchors,weights,_=overlap_weights(tr.data,12)
    ctx=objective.visit(tr,anchors,weights,seed=c['seed'],epoch=0,visit=0)
    phase=ctx['context']['sampling_phase'][anchors]
    chosen=ctx['selected'][:,0];rows=[]
    indices=[int(((phase==p)&chosen).nonzero()[0]) for p in phase.unique() if ((phase==p)&chosen).any()]
    features=move(load_or_build(tr,c['feature_directory'],device),device)
    with torch.no_grad():condition,_,_=model.encode(move(tr.data,device),features,stop=int(anchors[max(indices)])+1,backend=False)
    generator=torch.Generator(device=device).manual_seed(8091)
    for index in indices:
        _,valid,ix=action_windows(tr.data,anchors[index:index+1],12)
        valid=valid.to(device);truth=tr.data['q_reached'][ix.clamp_max(len(tr)-1)].to(device)
        clean=torch.where(valid[...,None],truth*model.action_scale+model.action_offset,0.)
        noise=torch.randn(clean.shape,generator=generator,device=device);t=torch.tensor([50],device=device)
        with torch.no_grad():prediction=model.denoiser(model.noise.add_noise(clean,noise,t),t,global_cond=condition[anchors[index:index+1].to(device)])
        x=prediction.detach().requires_grad_();context=slice_context(ctx,index,index+1)
        joint=masked_group_mse(x,clean,valid,weights[index:index+1].to(device))
        gradients={'joint':torch.autograd.grad(joint,x)[0]};losses={'joint':float(joint)}
        for term in ('position','rotation','hand_geometry'):
            saved=objective.config.copy()
            try:
                for key in ('position','rotation','hand_geometry'):objective.config[key]=saved[key] if key==term else 0.
                value,_=objective.loss(x,truth,valid,model.action_scale,model.action_offset,context)
                gradients[term]=torch.autograd.grad(value,x)[0];losses[term]=float(value)
            finally:objective.config=saved
        reference=gradients['joint'].flatten();norm=reference.norm();stats={}
        for name,gradient in gradients.items():
            g=gradient.flatten();gn=g.norm()
            stats[name]=dict(norm=float(gn),ratio_to_joint=float(gn/norm),cosine_to_joint=float(g.dot(reference)/(gn*norm)) if gn>0 else None)
        rows.append(dict(anchor=int(anchors[index]),sampling_phase=int(phase[index]),weighted_losses=losses,gradient_at_prediction=stats))
    return dict(scope=__doc__,trajectory=tr.identity,checkpoint_sha256=weight_sha,manifest_sha256=sha256(c['manifest']),coefficients=c['loss'],samples=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda');p.add_argument('--config',default='configs/visual_history_a.json');args=p.parse_args()
    print(json.dumps(audit(args.config,args.device),indent=2,allow_nan=False))
