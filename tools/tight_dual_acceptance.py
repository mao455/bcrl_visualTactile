"""Actual source replay acceptance. Prints measurements; creates no report files."""
import argparse,copy,json
import h5py,torch
from visuotactile.dual_data import Pool
from visuotactile.dual_training import load_config,move,nominal
from visuotactile.dual_deployment import SensorController
from visuotactile.position_control import project_processed_position_targets,REACHABLE_POSITION_EXECUTION


def replay(c,ticks=16,device='cuda'):
    tr=Pool(c['manifest']).trajectory(Pool(c['manifest']).ids('train')[0]);d=tr.data
    ctrl=SensorController(c,tr.metadata,device=device);model=ctrl.model
    n=min(ticks,len(tr));errors={'single_batch_rad':0.,'offline_online_rad':0.,'ideal_expert_reconstruction_rad':0.}
    generator=torch.Generator(device=device).manual_seed(c['seed'])
    if c['method']=='visual_history_b':
        from visuotactile.visual_history_b.feedback import inputs
        from visuotactile.visual_history_b.features import load_or_build
        features=move(load_or_build(tr,c['output']+'/features',device,limit=n),device)
        with torch.no_grad():cond,visual,_=model.encode(move(d,device),features,stop=n)
        front_diff=0.;rear_diff=0.;rearstate=None
    with h5py.File(tr.source,'r') as f:
        ep=f['episodes'][tr.entry['episode']]
        for t in range(n):
            frame=tr.frame(t)
            packet={k:torch.as_tensor(v[t:t+1]).to(device) for k,v in ep['obs'].items()}
            packet.update(image=frame['rgb'][None].to(device).float()/255,depth_m=frame['depth'][None].to(device),depth_valid=frame['depth_valid'][None].to(device))
            packet['step_id'].fill_(t);packet['episode_id'].zero_()
            # Replay observed previous issued/applied history, exactly as offline training.
            def previous(lane):
                if t and c['method']=='visual_history_b':
                    row=d['robot'][t].to(device)
                    ctrl.lanes[lane]['previous']=(row[116:145],row[145:174],packet['time_s'][0]-row[174])
            previous(0)
            actual=ctrl.act(packet)[0]
            if t==0:
                duplicate={k:v.expand(2,*v.shape[1:]).clone() for k,v in packet.items()}
                ctrl.act(duplicate,active=[1]);ctrl.lanes[1]['generator'].set_state(ctrl.lanes[0]['generator'].get_state())
                ctrl.lanes[1]['noise' if c['method']=='implicitrdp_fp' else 'plan']=ctrl.lanes[0]['noise' if c['method']=='implicitrdp_fp' else 'plan'].clone()
            else:
                previous(1);duplicate={k:v.expand(2,*v.shape[1:]).clone() for k,v in packet.items()}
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
                    front_diff=max(front_diff,float((current-cond[t:t+1]).abs().max()))
                    rear_diff=max(rear_diff,float((rear-visual[t:t+1]).abs().max()))
                    if t%3==0:plan=model.predict(cond[t:t+1],torch.randn(1,12,29,device=device,generator=generator))[0]
                    # Explicit full controller comparison uses the observed acquisition history.
                    cursor=t%3;ix=torch.arange(12,device=device)+cursor
                    inp=dict(robot=d['robot'][t:t+1].to(device)[None],visual=visual[t:t+1][None],plans=plan[ix.clamp_max(11)][None,None],plan_valid=(ix<12)[None,None],plan_cursor=torch.tensor([[cursor]],device=device),previous_nominal=(torch.zeros(29,device=device) if t==0 else last)[None,None],previous_nominal_valid=torch.tensor([[t>0]],device=device),valid=torch.ones(1,1,dtype=torch.bool,device=device),tactile={k:v[2*t:2*t+2].to(device)[None] for k,v in d['tactile'].items()},tactile_valid=d['tactile_valid'][2*t:2*t+2].to(device)[None])
                    raw,rearstate=ctrl.backend(inp,rearstate)
                    expected=ctrl.backend.compose_chain(plan[cursor][None,None],raw,None,d['limits'].to(device),previous=d['previous_target'][t][None,None].to(device))['u_pre'][0,0]
                    last=plan[cursor]
                ideal=d['u'][t]
            expected=project_processed_position_targets(expected,d['previous_target'][t].to(device),d['limits'].to(device),REACHABLE_POSITION_EXECUTION)
            errors['offline_online_rad']=max(errors['offline_online_rad'],float((actual-expected).abs().max()))
            errors['ideal_expert_reconstruction_rad']=max(errors['ideal_expert_reconstruction_rad'],float((project_processed_position_targets(ideal,d['previous_target'][t],d['limits'],REACHABLE_POSITION_EXECUTION)-d['u'][t]).abs().max()))
            transition={'target_after_rad':ep['transition/target_after_rad'][t]}
            for lane in [0,1]:
                request,stamp=ctrl.lanes[lane].pop('pending');ctrl.lanes[lane]['previous']=(request,torch.as_tensor(transition['target_after_rad']).to(device),stamp)
        saved=ctrl.lanes[0];ctrl.reset(1);assert ctrl.lanes[0] is saved
    if c['method']=='visual_history_b':errors.update(frontend_condition=front_diff,backend_visual=rear_diff)
    print(json.dumps(dict(method=c['method'],ticks=n,maximum_errors=errors),indent=2),flush=True)
    if max(errors.values())>2e-5:raise AssertionError('Real offline/online/batch parity failed')
    return errors

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--ticks',type=int,default=16);p.add_argument('--device',default='cuda');a=p.parse_args();replay(load_config(a.config),a.ticks,a.device)
