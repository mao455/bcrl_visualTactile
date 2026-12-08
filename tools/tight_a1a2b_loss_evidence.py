"""Fixed real contact/noise/timestep: direct slice and full-parameter gradients."""
import argparse,json,torch
from visuotactile.dual_data import Pool,path,atomic_json,sha256
from visuotactile.dual_training import load_config,load_frontend,move
from visuotactile.dual_temporal import overlap_weights,action_windows,masked_group_mse
from visuotactile.visual_history_b.features import load_or_build
from visuotactile.visual_history_a.objective import ReachedObjective,slice_context

def run(cfile):
    torch.set_num_threads(2);c=load_config(cfile);model,digest=load_frontend(c,device='cuda');model.train()
    tr=Pool(c['manifest']).trajectory(Pool(c['manifest']).ids('train')[0]);d=move(tr.data,'cuda')
    anchors,weights,_=overlap_weights(tr.data,12);objective=ReachedObjective(tr.metadata,c['loss']);context=objective.visit(tr,anchors,weights,seed=c['seed'],epoch=0,visit=0)
    contact=(tr.data['force'].reshape(len(tr),5,3).norm(dim=-1)>.1).any(-1)
    eligible=context['selected'][:,0]&contact[anchors];index=int(eligible.nonzero()[0]);a=anchors[index:index+1]
    y,valid,ix=action_windows(tr.data,a,12);z=tr.data['q_reached'][ix.clamp_max(len(tr)-1)]
    joint=c['method']=='visual_history_a2';truth=torch.cat((y,z),-1) if joint else z
    truth=truth.to('cuda');valid=valid.to('cuda');w=weights[index:index+1].to('cuda');ctx=slice_context(context,index,index+1)
    feature=move(load_or_build(tr,c['feature_directory'],'cuda'),'cuda');condition,_,_=model.encode(d,feature,stop=int(a)+1,backend=False)
    clean=torch.where(valid[...,None],truth*model.action_scale+model.action_offset,0.)
    generator=torch.Generator(device='cuda').manual_seed(8091);noise=torch.randn(clean.shape,device='cuda',generator=generator);t=torch.tensor([50],device='cuda')
    prediction=model.denoiser(model.noise.add_noise(clean,noise,t),t,global_cond=condition[a.to('cuda')])
    terms={}
    if joint:
        terms['L_u']=masked_group_mse(prediction[...,:29],clean[...,:29],valid,w)
        terms['L_q']=masked_group_mse(prediction[...,29:],clean[...,29:],valid,w)
        reached=prediction[...,29:];scale=model.reached_scale;offset=model.reached_offset
    else:
        terms['L_q']=masked_group_mse(prediction,clean,valid,w);reached=prediction;scale=model.action_scale;offset=model.action_offset
    coefficients=objective.config.copy()
    for term in ('position','rotation','hand_geometry'):
        objective.config={**coefficients,**{k:(coefficients[k] if k==term else 0.) for k in ('position','rotation','hand_geometry')}}
        terms[term]=objective.loss(reached,z.to('cuda'),valid,scale,offset,ctx)[0]
    objective.config={**coefficients,**{k:0. for k in ('position','rotation','hand_geometry')}}
    zero=objective.loss(reached,z.to('cuda'),valid,scale,offset,ctx)[0];assert float(zero)==0
    assert torch.autograd.grad(zero,prediction,retain_graph=True)[0].count_nonzero()==0
    objective.config=coefficients
    params=[p for p in model.parameters() if p.requires_grad];reference=terms['L_q']+(terms['L_u'] if joint else 0)
    ref=torch.autograd.grad(reference,params,retain_graph=True,allow_unused=True)
    refnorm=sum(float(v.square().sum()) for v in ref if v is not None)**.5;outputref=torch.autograd.grad(reference,prediction,retain_graph=True)[0]
    rows={}
    for name,loss in terms.items():
        grad=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True);direct=torch.autograd.grad(loss,prediction,retain_graph=True)[0]
        norm=sum(float(v.square().sum()) for v in grad if v is not None)**.5
        dot=sum(float(x.mul(y).sum()) for x,y in zip(grad,ref) if x is not None and y is not None)
        assert direct[~valid].count_nonzero()==0
        if joint:
            if name=='L_u':assert direct[...,29:].count_nonzero()==0
            else:assert direct[...,:29].count_nonzero()==0
        onorm=float(direct.norm());ornorm=float(outputref.norm())
        rows[name]=dict(weighted_loss=float(loss.detach()),full_parameter_gradient_norm=norm,cosine_to_joint=dot/(norm*refnorm) if norm else None,output_gradient_norm=onorm,output_cosine_to_joint=float((direct*outputref).sum())/(onorm*ornorm) if onorm else None,masked_gradient_nonzero=0,command_half_gradient_norm=float(direct[...,:29].norm()) if joint else None,reached_half_gradient_norm=float(direct[...,29:].norm()) if joint else onorm)
    out=path('outputs/matched_a1a2b_20261208')/(c['method']+'_loss_evidence.json')
    result=dict(method=c['method'],configuration=cfile,checkpoint_sha256=digest,statistics_sha256=sha256(c['statistics']),trajectory=tr.identity,anchor=int(a),diffusion_timestep=50,noise_seed=8091,coefficients=coefficients,FK_slots=list(range(objective.commit)),hand_geometry_slots=[0],hand_sampling='phase-stratified half of unique source actions; inverse inclusion correction',source_weights='inverse overlap; global valid source-action mean',zero_coefficients_zero_gradient=True,terms=rows,scope='one fixed actual contact sample; full network and direct output gradients; no coefficient tuning')
    atomic_json(out,result);print(json.dumps(result))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args();run(a.config)
