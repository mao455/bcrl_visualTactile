"""Fixed-history old/new B checkpoint and serial/vectorized diffusion evidence."""
import json,subprocess,sys,types,torch
from visuotactile.dual_data import Pool,path,sha256,atomic_json
from visuotactile.dual_training import load_config,load_frontend,statistics,move
from visuotactile.visual_history_b.feedback import new_feedback,inputs
from visuotactile.visual_history_b.features import load_or_build
from visuotactile.position_control import project_processed_position_targets,REACHABLE_POSITION_EXECUTION

OUT=path('outputs/matched_a1a2b_20261208')
REFERENCE='bf5af9a1'

def historical(module,file):
    source=subprocess.check_output(['git','show',REFERENCE+':'+file],text=True)
    loaded=types.ModuleType(module);loaded.__package__=module.rsplit('.',1)[0];sys.modules[module]=loaded
    exec(compile(source,REFERENCE+':'+file,'exec'),loaded.__dict__)
    return loaded

def metric(a,b):
    delta=(a-b).abs().float().flatten()
    return dict(max=float(delta.max()),p95=float(torch.quantile(delta,.95)),different=int((delta!=0).sum()))

def run():
    torch.set_num_threads(2);device='cuda';c=load_config('configs/visual_history_b.json');tr=Pool().trajectory(Pool().ids('train')[0]);d=move(tr.data,device)
    model,digest=load_frontend(c,device=device);saved=torch.load(path(c['output'])/'frontend.pt',map_location='cpu',weights_only=False)
    old=historical('visuotactile.visual_history_b._baseline_reference','visuotactile/visual_history_b/model.py').VisualHistoryPolicy(statistics(c)).to(device).eval();old.load_state_dict(saved['ema'],strict=True);del saved
    features=move(load_or_build(tr,path(c['feature_directory']),device),device);n=96
    with torch.no_grad():
        condition,rear,_=model.encode(d,features,stop=n);reference,refrear,_=old.encode_reference(d,features,stop=n);batch,batchrear,_=model.encode_vectorized(d,features,stop=n)
        assert torch.equal(condition,reference) and torch.equal(rear,refrear)
        g=torch.Generator(device=device).manual_seed(c['seed']);serial_plans=[];batch_plans=[];steps=[];predict_delta=[]
        for t in range(n):
            if t%3==0:
                noise=torch.randn(1,12,29,device=device,generator=g);x=noise.clone();xb=noise.clone();model.sampler.set_timesteps(16,device=device)
                trace=[]
                for level in model.sampler.timesteps:
                    v=model.denoiser(x,level,global_cond=condition[t:t+1]);vb=model.denoiser(xb,level,global_cond=batch[t:t+1])
                    x=model.sampler.step(v,level,x,eta=0.).prev_sample;xb=model.sampler.step(vb,level,xb,eta=0.).prev_sample
                    trace.append(dict(diffusion_step=int(level),denoiser=metric(v,vb),sample=metric(x,xb)))
                plan=(x[0]-model.action_offset)/model.action_scale;bplan=(xb[0]-model.action_offset)/model.action_scale
                original=old.predict(reference[t:t+1],noise)[0];assert torch.equal(plan,original)
                predict_delta.append(metric(plan,bplan));steps.append(dict(tick=t,steps=trace))
            serial_plans.append(plan);batch_plans.append(bplan)
        plans=torch.stack(serial_plans);bplans=torch.stack(batch_plans);cursor=torch.arange(n,device=device)%3
        backend=new_feedback(statistics(c),method='visual_history_b').to(device).eval();weight=torch.load(path(c['output'])/'backend.pt',map_location='cpu',weights_only=False);backend.load_state_dict(weight['model'],strict=True)
        previous=historical('visuotactile.models._baseline_dp_reference','visuotactile/models/native_dp.py')
        oldfactory=historical('visuotactile.visual_history_b._baseline_feedback_reference','visuotactile/visual_history_b/feedback.py');oldfactory.TargetResidual=previous.TargetResidual
        oldbackend=oldfactory.new_feedback(statistics(c)).to(device).eval();oldbackend.load_state_dict(weight['model'],strict=True)
        inp=inputs(d,rear,plans,cursor,0,n);raw,_=backend(inp);oldraw,_=oldbackend(inp);assert torch.equal(raw,oldraw)
        base=plans[torch.arange(n,device=device),cursor][None];kwargs=dict(previous=d['previous_target'][:n][None])
        chain=backend.compose_chain(base,raw,None,d['limits'],**kwargs);oldchain=oldbackend.compose_chain(base,oldraw,None,d['limits'],**kwargs)
        assert torch.equal(chain['u_exec'],oldchain['u_exec'])
        braw,_=backend(inputs(d,batchrear,bplans,cursor,0,n));bbase=bplans[torch.arange(n,device=device),cursor][None];bchain=backend.compose_chain(bbase,braw,None,d['limits'],**kwargs)
        zero=backend.compose_chain(base,torch.zeros_like(raw),None,d['limits'],**kwargs)
        projected=project_processed_position_targets(base,kwargs['previous'],d['limits'],REACHABLE_POSITION_EXECUTION);zero_difference=metric(zero['u_exec'],projected);print('zero residual projection',zero_difference,flush=True)
        torch.testing.assert_close(zero['u_exec'],projected,rtol=0,atol=1e-6)
        result=dict(reference_commit=REFERENCE,frontend_sha256=digest,backend_sha256=sha256(path(c['output'])/'backend.pt'),trajectory=tr.identity,strict_old_new_state_load=True,zero_residual_projection=zero_difference,old_new_prediction_and_command_max_rad=0.,history_scope='same fixed recorded receipts; old proposal-history bug separately tested by counterexamples',condition=metric(condition,batch),backend_visual=metric(rear,batchrear),diffusion=steps,plan=metric(plans,bplans),proposal=metric(chain['u_pre'],bchain['u_pre']),command=metric(chain['u_exec'],bchain['u_exec']),first_divergence='vectorized feature fusion/readout before conditional projection; no lane mixing in isolated single trajectory',production_encoding='sequential_lane_reference_v1')
        atomic_json(OUT/'B_compatibility_and_diffusion.json',result);print(json.dumps({k:v for k,v in result.items() if k!='diffusion'}))
if __name__=='__main__':run()
