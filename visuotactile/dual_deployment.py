"""Sensor-only adapters to the existing postprocessed absolute-target executor."""
import json,time
from pathlib import Path
import torch
from .dual_data import path,ROOT,latest_force,atomic_json,measured_q
from .dual_training import load_frontend,statistics,identity
from .dual_methods import VISUAL_METHODS,require_known,control_plan
from .native_data import depth_grid,robot_rows
from .position_control import REACHABLE_POSITION_EXECUTION,project_processed_position_targets


class SensorController:
    def __init__(self,c,metadata,*,checkpoint=None,device='cuda',backend_checkpoint=None,feedback=True):
        require_known(c['method'])
        if c['method']=='visual_history_a1' and not feedback:raise ValueError('A1 geometry-only frontend cannot drive PD commands')
        self.c=c;self.device=device
        # Model construction must not perturb environment/event RNG streams.
        from .dual_training import rng_state,restore_rng
        construction_rng=rng_state()
        try:self.model,self.front_sha=load_frontend(c,checkpoint,device)
        finally:restore_rng(construction_rng)
        self.limits=torch.as_tensor(metadata['joint_limits_rad'][0],device=device)
        self.lanes={};self.backend=None;self.dino=None
        if c['method'] in VISUAL_METHODS:
            from .models.native_vision import NativeDinoSpatial
            from .visual_history_b.feedback import new_feedback
            construction_rng=rng_state()
            try:self.dino=NativeDinoSpatial().to(device).eval()
            finally:restore_rng(construction_rng)
            p=path(backend_checkpoint or str(path(c['output'])/'backend.pt'))
            if feedback:
                saved=torch.load(p,map_location='cpu',weights_only=False)
                if saved['identity']!=dict(identity(c,'backend'),frontend_sha256=self.front_sha):raise ValueError('Mismatched feedback/frontend')
                construction_rng=rng_state()
                try:self.backend=new_feedback(statistics(c),method=c['method']).to(device).eval()
                finally:restore_rng(construction_rng)
                self.backend.load_state_dict(saved['model'],strict=True)

    def reset(self,lane):self.lanes.pop(lane,None)

    @torch.no_grad()
    def act(self,packet,active=None):
        n=len(packet['proprio']);active=list(range(n)) if active is None else active
        commands=packet['actuator_target_rad'].clone()
        for lane in active:
            p={k:v[lane].to(self.device) for k,v in packet.items() if isinstance(v,torch.Tensor)}
            episode=int(p['episode_id']);tick=int(p['step_id']);state=self.lanes.get(lane)
            if state is None or state['episode']!=episode:
                if tick!=0:raise ValueError('Missing real reset history')
                state=dict(episode=episode,next_tick=0,started=p['time_s'],memory=None,backend=None,previous=None,
                    previous_nominal=None,observations={},generator=torch.Generator(device=self.device).manual_seed(self.c['seed']))
                self.lanes[lane]=state
            if tick!=state['next_tick']:raise ValueError('Duplicated/skipped observation')
            q=measured_q(p)
            qdot=p['proprio'][29:58];previous=p['actuator_target_rad']
            force,fv=latest_force(p['contact_substeps_local_N'][None],p['contact_time_s'][None],p['contact_valid'][None],p['time_s'][None])
            rgb=(p['image'][:,:3]*255).round().to(torch.uint8)
            if (p['camera_time_s']>p['time_s']+1e-6).any():raise ValueError('Future RGB-D')
            obs=dict(q=q,force=force[0],force_valid=fv[0],rgb=rgb,camera_valid=p['camera_valid'])
            state['observations'][tick]=obs
            state['observations']={k:v for k,v in state['observations'].items() if k>=tick-16}
            if self.c['method']=='implicitrdp_fp':
                if tick%6==0:
                    r=tick;old=state['observations'].get(r-1);state['refresh']=r;state['anchor']=q.clone()
                    state['slow']=dict(rgb=torch.stack((torch.zeros_like(rgb) if old is None else old['rgb'],rgb))[None],
                        slow_q=torch.stack((torch.zeros_like(q) if old is None else old['q'],q))[None],
                        slow_force=torch.stack((torch.zeros_like(force[0]) if old is None else old['force'],force[0]))[None],
                        slow_force_valid=torch.stack((torch.zeros_like(fv[0]) if old is None else old['force_valid'],fv[0]))[None],
                        slow_valid=torch.tensor([[old is not None,True]],device=self.device),
                        slow_camera_valid=torch.stack((torch.zeros_like(p['camera_valid']) if old is None else old['camera_valid'],p['camera_valid']))[None])
                    state['noise']=torch.randn(1,16,44,device=self.device,generator=state['generator']);state['slow_tokens']=None
                r=state['refresh'];fast=torch.zeros(1,16,15,device=self.device);valid=torch.zeros_like(fast,dtype=torch.bool)
                for i in range(16):
                    arrived=state['observations'].get(r-1+i)
                    if arrived is not None:fast[0,i]=arrived['force'];valid[0,i]=arrived['force_valid']
                b=dict(state['slow'],force=fast,force_valid=valid)
                if state['slow_tokens'] is None:state['slow_tokens']=self.model.slow(self.model.normalize_inputs(b))
                pred=self.model.predict(b,state['noise'],state['slow_tokens'])
                requested=pred[0,1+tick-r,:29]+state['anchor']
            else:
                past=torch.zeros(61,device=self.device)
                if state['previous'] is not None:
                    request,applied,stamp=state['previous'];past=torch.cat((request,applied,(p['time_s']-stamp).float().repeat(2),torch.ones(1,device=self.device)))
                robot=robot_rows(q,qdot,previous,past,p['time_s']-state['started'])
                frame=dict(patches=self.dino(rgb),depth=depth_grid(p['depth_m'],p['depth_valid']),time=p['camera_time_s'],valid=p['camera_valid'])
                state['memory']=self.model.observe(robot,p['time_s'],tick,frame,state['memory'])
                if tick%3==0:
                    cond=self.model.condition(state['memory'],p['time_s'])
                    prediction=self.model.predict(cond,torch.randn(1,12,self.model.output_dim,device=self.device,generator=state['generator']))[0]
                    state['plan']=control_plan(self.c['method'],prediction)
                    if self.c['method']=='visual_history_a2':state['joint_prediction']=prediction.detach().clone()
                cursor=tick%3;ix=torch.arange(12,device=self.device)+cursor;nominal=state['plan'][cursor]
                inp=dict(robot=robot[None,None],visual=self.model.readout(state['memory'],p['time_s'],backend=True)[:,None],
                    plans=state['plan'][ix.clamp_max(11)][None,None],plan_valid=(ix<12)[None,None],
                    plan_cursor=torch.tensor([[cursor]],device=self.device),
                    previous_nominal=(torch.zeros_like(q) if state['previous_nominal'] is None else state['previous_nominal'])[None,None],
                    previous_nominal_valid=torch.tensor([[state['previous_nominal'] is not None]],device=self.device),
                    valid=torch.ones(1,1,dtype=torch.bool,device=self.device),
                    tactile={out:p[k][None] for k,out in [('contact_substeps_w_N','force_w_N'),('contact_substeps_local_N','force_local_N'),
                        ('finger_position_base_m','position_base_m'),('finger_rotation_base','rotation_base'),('contact_time_s','time_s')]},
                    tactile_valid=p['contact_valid'].expand(1,2))
                if self.backend is None:
                    requested=nominal
                else:
                    raw,state['backend']=self.backend(inp,state['backend'])
                    requested=self.backend.compose_chain(nominal[None,None],raw,None,self.limits,previous=previous[None,None])['u_pre'][0,0]
                state['previous_nominal']=nominal
            command=project_processed_position_targets(requested,previous,self.limits,REACHABLE_POSITION_EXECUTION)
            # History records the request sent to the environment, never the
            # unbounded residual proposal before the reachable-set projection.
            state['execution_diagnostics']=dict(proposal=requested.detach().clone(),submitted=command.detach().clone())
            if self.c['method'] in VISUAL_METHODS:
                anchor=previous if self.c['method']=='visual_history_a1' else project_processed_position_targets(nominal,previous,self.limits,REACHABLE_POSITION_EXECUTION)
                state['execution_diagnostics']['control_anchor']=anchor.detach().clone()
            state['pending']=(command.detach().clone(),p['time_s'].clone());state['next_tick']+=1
            commands[lane]=command.to(commands.device)
        return commands

    def observe_execution(self,transition,active=None):
        active=list(self.lanes) if active is None else active
        updates={}
        for lane in active:
            s=self.lanes[lane];request,stamp=s['pending']
            # A takeover can replace the command at the environment boundary.
            if transition.get('position_requested_rad') is not None:
                request=transition['position_requested_rad'][lane].detach().to(self.device).clone()
            applied=transition['target_after_rad'][lane].detach().to(self.device).clone()
            if request.shape!=(29,) or applied.shape!=(29,) or not torch.isfinite(request).all() or not torch.isfinite(applied).all():
                raise ValueError('Invalid native execution receipt')
            updates[lane]=(request,applied,stamp)
        # Validate every active lane before consuming any pending command.
        for lane,value in updates.items():
            self.lanes[lane].pop('pending')
            self.lanes[lane]['previous']=value
            self.lanes[lane]['execution_diagnostics'].update(issued=value[0],applied=value[1])



class _Lease:
    """Finite local engineering worker; no global resource or process changes."""
    def __init__(self,seconds=900):self.deadline=time.time()+seconds;self.wait_s=0.
    def check(self):
        if time.time()>self.deadline:raise TimeoutError('Finite wiring acceptance expired')
    def block(self,*args,**kwargs):
        from contextlib import nullcontext
        self.check();return nullcontext()


def closed_loop(c,*,checkpoint=None,ticks=16,device='cuda'):
    if not 1<=ticks<=120:raise ValueError('Engineering smoke only: 1..120 control ticks')
    from isaaclab.app import AppLauncher
    app=AppLauncher(headless=True,enable_cameras=True,device='cpu',fast_shutdown=False,
        kit_args='--/renderer/multiGpu/enabled=false --/plugins/carb.tasking.plugin/threadCount=2 --/persistent/physics/numThreads=2 --/app/extensions/fsWatcherEnabled=false').app
    import isaacsimenvs
    from .native_evaluation import make_env
    from .narrow_data import configure_direct_reset_lanes
    from scripts.tight_layout_20261116.pilot import reset_configuration
    lease=_Lease();env=make_env(True,lease,num_envs=1,scene_queries=True,camera_content_validation=True)
    config=json.loads(path('configs/tight_state.json').read_text());seed=291202101
    configure_direct_reset_lanes(env,[reset_configuration(config['domain'],seed,.1)])
    env.action_control_mode='native_command_clipped_pre_delay';env.reset(seed=seed)
    env.action_control_mode='absolute_joint_position_target_rad'
    metadata=env.research_metadata();metadata['config']=env.cfg.to_dict()
    controller=SensorController(c,metadata,checkpoint=checkpoint,device=device)
    maximum=0.;done=False;completed=0
    for tick in range(ticks):
        lease.check();command=controller.act(env.research_packet)
        _,_,terminated,truncated,_=env.step(command)
        transition=env.last_transition;controller.observe_execution(transition)
        maximum=max(maximum,float((command-transition['target_after_rad']).abs().max()))
        completed+=1
        if bool((terminated|truncated).any()):done=True;break
    result=dict(software_complete=True,method=c['method'],control_ticks=completed,physics_hz=120,control_hz=60,
                development_seed=seed,maximum_command_to_pd_error_rad=maximum,episode_ended=done,
                scope='finite native actuator wiring; not a success-rate experiment')
    # Existing Kit shutdown has known SDK faults; the isolated CLI exits after durable receipt.
    out=path(c['output'])/'wiring';out.mkdir(exist_ok=True,parents=True);atomic_json(out/'result.json',result)
    print(json.dumps(result),flush=True)
    from .native_evaluation import exit_completed_kit_worker
    exit_completed_kit_worker(out)
