"""Actual source replay acceptance. Prints measurements; creates no report files."""
import argparse,json
import h5py,torch
from visuotactile.dual_data import Pool
from visuotactile.dual_training import load_config,move
from visuotactile.dual_methods import VISUAL_METHODS,control_plan
from visuotactile.dual_deployment import SensorController
from visuotactile.position_control import project_processed_position_targets,REACHABLE_POSITION_EXECUTION


def replay(c,ticks=16,device='cuda',*,trajectory_id=None,require_vectorized_parity=False):
    if ticks<1:raise ValueError('Positive replay tick count required')
    pool=Pool(c['manifest']);tr=pool.trajectory(trajectory_id or pool.ids('train')[0]);d=tr.data
    ctrl=SensorController(c,tr.metadata,device=device);model=ctrl.model
    n=min(ticks,len(tr));optimized={};errors={'single_batch_rad':0.,'offline_online_rad':0.,'ideal_expert_reconstruction_rad':0.}
    generator=torch.Generator(device=device).manual_seed(c['seed'])
    visual_method=c['method'] in VISUAL_METHODS
    if visual_method:
        from visuotactile.visual_history_b.features import load_or_build
        cached=load_or_build(tr,c.get('feature_directory',c['output']+'/features'),device)
        features=move({k:v[:n] for k,v in cached.items()},device)
        with torch.no_grad():
            cond,visual,_=model.encode_vectorized(move(d,device),features,stop=n)
            reference,reference_visual,_=model.encode_reference(move(d,device),features,stop=n)
        optimized['condition']=float((cond-reference).abs().max())
        optimized['backend_visual']=float((visual-reference_visual).abs().max())
        front_diff=0.;rear_diff=0.;rearstate=None;optimized_state=None
    with h5py.File(tr.source,'r') as f:
        ep=f['episodes'][tr.entry['episode']]
        for t in range(n):
            frame=tr.frame(t)
            packet={k:torch.as_tensor(v[t:t+1]).to(device) for k,v in ep['obs'].items()}
            packet.update(image=frame['rgb'][None].to(device).float()/255,depth_m=frame['depth'][None].to(device),depth_valid=frame['depth_valid'][None].to(device))
            packet['step_id'].fill_(t);packet['episode_id'].zero_()
            actual=ctrl.act(packet)[0]
            duplicate={k:v.expand(2,*v.shape[1:]).clone() for k,v in packet.items()}
            other=ctrl.act(duplicate,active=[1])[1]
            errors['single_batch_rad']=max(errors['single_batch_rad'],float((actual-other).abs().max()))
            if c['method']=='implicitrdp_fp':
                from visuotactile.implicitrdp_fp.data import sample,collate
                r=t//6*6
                if t%6==0:noise=torch.randn(1,16,44,device=device,generator=generator);slow=None
                b=collate([sample(tr,r,known_until=t,supervise=False)],device)
                with torch.no_grad():
                    if slow is None:slow=model.slow(model.normalize_inputs(b))
                    expected=model.predict(b,noise,slow)[0,1+t-r,:29]+d['q'][r].to(device)
                ideal=(d['u'][t]-d['q'][r])+d['q'][r]
            else:
                with torch.no_grad():
                    current=model.condition(ctrl.lanes[0]['memory'],packet['time_s'][0])
                    rear=model.readout(ctrl.lanes[0]['memory'],packet['time_s'][0],backend=True)
                    front_diff=max(front_diff,float((current-reference[t:t+1]).abs().max()))
                    rear_diff=max(rear_diff,float((rear-reference_visual[t:t+1]).abs().max()))
                    errors['sequential_condition']=max(errors.get('sequential_condition',0.),float((current-reference[t:t+1]).abs().max()))
                    if t%3==0:
                        noise=torch.randn(1,12,model.output_dim,device=device,generator=generator)
                        optimized_plan=control_plan(c['method'],model.predict(cond[t:t+1],noise)[0])
                        plan=control_plan(c['method'],model.predict(reference[t:t+1],noise)[0])
                        same_condition_plan=control_plan(c['method'],model.predict(current,noise)[0])
                        errors['identical_condition_plan']=max(errors.get('identical_condition_plan',0.),float((same_condition_plan-ctrl.lanes[0]['plan']).abs().max()))
                        optimized['plan_rad']=max(optimized.get('plan_rad',0.),float((optimized_plan-plan).abs().max()))
                    # Explicit full controller comparison uses the observed acquisition history.
                    cursor=t%3;ix=torch.arange(12,device=device)+cursor
                    inp=dict(robot=d['robot'][t:t+1].to(device)[None],visual=reference_visual[t:t+1][None],plans=plan[ix.clamp_max(11)][None,None],plan_valid=(ix<12)[None,None],plan_cursor=torch.tensor([[cursor]],device=device),previous_nominal=(torch.zeros(29,device=device) if t==0 else last)[None,None],previous_nominal_valid=torch.tensor([[t>0]],device=device),valid=torch.ones(1,1,dtype=torch.bool,device=device),tactile={k:v[2*t:2*t+2].to(device)[None] for k,v in d['tactile'].items()},tactile_valid=d['tactile_valid'][2*t:2*t+2].to(device)[None])
                    raw,rearstate=ctrl.backend(inp,rearstate)
                    expected=ctrl.backend.compose_chain(plan[cursor][None,None],raw,None,d['limits'].to(device),previous=d['previous_target'][t][None,None].to(device))['u_pre'][0,0]
                    optimized_input=dict(inp,visual=visual[t:t+1][None],plans=optimized_plan[ix.clamp_max(11)][None,None],previous_nominal=(torch.zeros(29,device=device) if t==0 else optimized_last)[None,None])
                    optimized_raw,optimized_state=ctrl.backend(optimized_input,optimized_state)
                    optimized_command=ctrl.backend.compose_chain(optimized_plan[cursor][None,None],optimized_raw,None,d['limits'].to(device),previous=d['previous_target'][t][None,None].to(device))['u_pre'][0,0]
                    project=lambda value:project_processed_position_targets(value,d['previous_target'][t].to(device),d['limits'].to(device),REACHABLE_POSITION_EXECUTION)
                    optimized['command_rad']=max(optimized.get('command_rad',0.),float((project(optimized_command)-project(expected)).abs().max()))
                    last=plan[cursor];optimized_last=optimized_plan[cursor]
                ideal=d['u'][t]
            expected=project_processed_position_targets(expected,d['previous_target'][t].to(device),d['limits'].to(device),REACHABLE_POSITION_EXECUTION)
            errors['offline_online_rad']=max(errors['offline_online_rad'],float((actual-expected).abs().max()))
            errors['ideal_expert_reconstruction_rad']=max(errors['ideal_expert_reconstruction_rad'],float((project_processed_position_targets(ideal,d['previous_target'][t],d['limits'],REACHABLE_POSITION_EXECUTION)-d['u'][t]).abs().max()))
            # This is recorded-history replay. Exercise observe_execution on both
            # lanes and compare, without ever overwriting the controller's state.
            applied=d['u'][t].to(device).expand(2,-1)
            receipt={'target_after_rad':applied}
            if visual_method:
                # Legacy position histories use the executed target in both slots.
                issued=(torch.as_tensor(ep['transition/position_requested_rad'][t],device=device).expand(2,-1)
                        if 'transition/position_requested_rad' in ep else applied)
                receipt['position_requested_rad']=issued
            ctrl.observe_execution(receipt,active=[0,1])
            if visual_method and t+1<n:
                row=d['robot'][t+1].to(device)
                for lane in (0,1):
                    request,executed,_=ctrl.lanes[lane]['previous']
                    diff=(torch.cat((request,executed))-row[116:174]).abs().max()
                    errors['recorded_history_rad']=max(errors.get('recorded_history_rad',0.),float(diff))
        saved=ctrl.lanes[0];ctrl.reset(1);assert ctrl.lanes[0] is saved
    if visual_method:errors.update(frontend_condition=front_diff,backend_visual=rear_diff)
    # The ideal reconstruction metric checks the executor on u, including for A.
    print(json.dumps(dict(history_source='recorded_transitions',method=c['method'],trajectory=tr.identity,ticks=n,maximum_errors=errors,optimized_encoding_differences=optimized,optimized_encoding_within_2e_5=max(optimized.values(),default=0.)<=2e-5,scope='strict sequential offline/online/two-lane command parity; vectorized training arithmetic measured separately, not certified bitwise equivalent'),indent=2),flush=True)
    if max(errors.values())>2e-5:raise AssertionError('Real offline/online/batch parity failed')
    if require_vectorized_parity and max(optimized.values(),default=0.)>2e-5:
        raise AssertionError('Vectorized training arithmetic exceeds the 2e-5 parity bound; sequential parity is separate')
    return errors

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--ticks',type=int,default=16);p.add_argument('--device',default='cuda');p.add_argument('--trajectory');p.add_argument('--require-vectorized-parity',action='store_true');a=p.parse_args();replay(load_config(a.config),a.ticks,a.device,trajectory_id=a.trajectory,require_vectorized_parity=a.require_vectorized_parity)
