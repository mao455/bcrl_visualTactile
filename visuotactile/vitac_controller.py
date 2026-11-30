"""One native position-policy interface for the transferred author model."""
from types import SimpleNamespace
import time
import numpy as np
import torch
from .vitac_data import causal_window, resize_rgb, image_tensor
from .vitac_model import make_model
from third_party.vitacformer.aggregation import make_aggregator
from .vitac_execution import BlockExecution, execution_config
from .position_control import project_processed_position_targets


def comparison_timing(controller):
    rows=getattr(controller,'comparison_timings',[])
    if not rows:return None
    wall=np.asarray([r['role_control_s']+r['separate_dino_s'] for r in rows])
    return dict(calls=rows,total_wall_s=wall.tolist(),mean_s=float(wall.mean()),p50_s=float(np.median(wall)),
                p95_s=float(np.quantile(wall,.95)),max_s=float(wall.max()),
                scope='Synchronized observed role-control call plus its separately measured DINO call; full batch duration per participating lane, not divided; actual1 lane per role in main comparison; excludes physics/rendering and record writes')


class NativeLane:
    policy_kind='vitacformer'
    planning_stride=6
    contact_gate=False
    def __init__(self,model,statistics,limits,adapter,device,execution=None):
        self.model=model;self.statistics=statistics;self.adapter=adapter;self.device=device
        self.execution=execution_config(execution);self.planning_stride=self.execution['planning_stride']
        self.base=SimpleNamespace(limits=limits.to(device),deterministic=True)
        self.reset()
    def reset(self):
        self.times=[];self.q=[];self.force_times=[];self.forces=[];self.force_valid=[]
        self.selector=BlockExecution(self.execution);self.aggregator=self.selector.author;self.aggregated=None;self.blocks=[];self.last_images=[None]*3;self.last_image_times=[None]*3;self.query_timings=[];self.tick_timings=[];self.sensor_queries=[];self.execution_rows=[]
        self.episode=None;self.plan=torch.zeros(1,100,29,device=self.device)
        self.nominal=torch.zeros(1,29,device=self.device);self.command=self.nominal.clone();self.delta=self.nominal.clone()
        self.residual_diagnostics={};self.feedback_errors=[];self.query_ticks=[];self.input_count=0
    def normalize(self,key,value):
        s=self.statistics[key]
        return ((value-np.asarray(s['mean'],np.float32))/np.asarray(s['std'],np.float32)).astype(np.float32)
    def observe(self,packet,diagnostics,lane):
        start=time.perf_counter();tick=int(packet['step_id'][lane]);episode=int(packet['episode_id'][lane])
        if self.episode!=episode or tick==0:
            self.reset();self.episode=episode
        now=float(packet['time_s'][lane]);q=diagnostics['joint_position_rad'][lane].detach().cpu().numpy().copy()
        self.times.append(now);self.q.append(q)
        ct=packet['contact_time_s'][lane].detach().cpu().numpy();force=packet['contact_substeps_local_N'][lane].detach().cpu().numpy().reshape(2,15)
        valid=bool(packet['contact_valid'][lane])
        if np.any(ct>now+1e-7):raise ValueError('A future tactile measurement entered the policy')
        self.force_times.extend(ct.tolist());self.forces.extend(force);self.force_valid.extend([valid,valid])
        pixels=packet['image'][lane,:,:3].detach().cpu()
        if pixels.dtype!=torch.uint8:
            quantized=(pixels*255).round().to(torch.uint8)
            if not torch.allclose(pixels,quantized.float()/255,atol=1e-7,rtol=0):raise ValueError('Non-reversible real RGB packet')
            pixels=quantized
        for cam in range(3):
            if bool(packet['camera_valid'][lane,cam]) and float(packet['camera_time_s'][lane,cam])<=now+1e-8:
                self.last_images[cam]=pixels[cam].numpy().copy()
                self.last_image_times[cam]=float(packet['camera_time_s'][lane,cam])
            if self.last_images[cam] is None:raise ValueError('No arrived real camera frame')
        queried=tick%self.planning_stride==0
        if queried:
            h=causal_window(np.asarray(self.times),np.asarray(self.q),np.asarray(self.force_times),np.asarray(self.forces),np.asarray(self.force_valid),now)
            image=torch.from_numpy(resize_rgb(np.stack(self.last_images)))[None].to(self.device)
            qhist=torch.from_numpy(self.normalize('qpos',h['qpos']).reshape(1,-1)).to(self.device)
            tactile=torch.from_numpy(self.normalize('tactile',h['tactile']).reshape(1,-1)).to(self.device)
            torch.cuda.synchronize();query_start=time.perf_counter()
            action,_,(mu,logvar),_=self.model(qhist,image_tensor(image),None,tactile,use_gt_tactile=False)
            if mu is not None or logvar is not None:raise ValueError('Deployment must bypass the action posterior')
            predicted=action[0].float().cpu().numpy();s=self.statistics['actions']
            absolute=predicted*np.asarray(s['std'],np.float32)+np.asarray(s['mean'],np.float32)+q[None]
            self.blocks=[(t,b) for t,b in self.blocks if tick-t<100];self.blocks.append((tick,absolute))
            self.plan=torch.from_numpy(absolute)[None].to(self.device)
            self.aggregated=self.selector.query(tick,absolute)
            self.query_timings.append(time.perf_counter()-query_start);self.query_ticks.append(tick)
            self.sensor_queries.append(dict(tick=tick,simulation_s=now,camera_s=list(self.last_image_times),
                proprio_grid_s=h['proprio_grid'].tolist(),proprio_arrival_s=[self.times[max(0,int(i))] for i in h['proprio_index']],
                tactile_grid_s=h['tactile_grid'].tolist(),tactile_arrival_s=[self.force_times[max(0,int(i))] for i in h['force_index']],
                tactile_valid=h['history_force_valid'].tolist(),query_wall_s=self.query_timings[-1],
                real_blocks=len(self.selector.blocks),anchor_q_rad=q.tolist()))
        candidate=self.selector.action(tick)
        self.nominal=torch.from_numpy(candidate)[None].to(self.device)
        previous=packet['actuator_target_rad'][lane:lane+1].to(self.device)
        self.command=project_processed_position_targets(self.nominal,previous,self.base.limits,self.adapter)
        self.delta=torch.zeros_like(self.command);self.input_count+=1
        self.tick_timings.append(time.perf_counter()-start)
        self.execution_rows.append(dict(tick=tick,simulation_s=now,queried=queried,query_tick=self.selector.query_tick,
            slot=tick-self.selector.query_tick,control_wall_s=self.tick_timings[-1],q_before=q.copy(),
            previous_actuator=previous[0].detach().cpu().numpy().copy(),selected=candidate.copy(),projected=self.command[0].detach().cpu().numpy().copy()))
        return self.command[0]
    def observe_execution(self,transition):
        actual=transition['position_requested_rad'].to(self.device)
        error=float((actual-self.command).abs().max())
        self.feedback_errors.append(error)
        if error>1e-6:raise ValueError('The native executor did not receive this policy command')
    def inference_metrics(self):
        def stats(x):
            a=np.asarray(x);return dict(count=len(a),mean=float(a.mean()),p50=float(np.median(a)),p95=float(np.quantile(a,.95)),max=float(a.max()))
        e2e=[r['end_to_end_wall_s'] for r in self.execution_rows if 'end_to_end_wall_s' in r]
        return dict(summary=dict(query_wall_s=stats(self.query_timings),control_wall_s=stats(self.tick_timings),
                    **(dict(end_to_end_wall_s=stats(e2e)) if e2e else {})),pending_cuda_events=0,
                    timing_scope='Synchronized actual queries; complete control-call wall times separately',
                    wall_scope='Real RGB resize/normalization, causal history, native model and CPU action return',
                    excludes='Physics/rendering, resource waits, serialization',
                    batch_observed_counts=dict(real_control_observations=self.input_count,queries=len(self.query_ticks)),
                    query_ticks=self.query_ticks,execution=self.execution,planning_hz=self.execution['planning_hz'],control_hz=60,modalities=['three real RGB','29 joint positions','five local 3-axis forces'],
                    action_posterior=False,teacher_future=False,dino=False,diffusion=False)


class ViTacBatchedController:
    policy_kind='vitacformer'
    def __init__(self,saved,metadata,dino,count,**kwargs):
        if saved.get('expected_decoder_readout') is not None and saved['config'].get('decoder_readout')!=saved['expected_decoder_readout']:
            raise ValueError('Checkpoint decoder readout mismatch')
        self.device=torch.device('cuda');self.model=make_model(saved["config"].get("decoder_readout",0)).to(self.device).eval();self.model.load_state_dict(saved['model'])
        limits=torch.tensor(metadata['joint_limits_rad'],dtype=torch.float32)
        lane_class=NativeLane
        if saved.get('diagnostic_aggregation')=='historical_c0a':
            from .vitac_acceptance import historical_lane
            lane_class=historical_lane()
        self.lanes=[lane_class(self.model,saved['statistics'],limits[i],metadata['execution_adapter'],self.device,**(dict(execution=saved.get('execution')) if lane_class is NativeLane else {})) for i in range(count)]
    def act(self,packet,diagnostics,active,**kwargs):
        commands=packet['actuator_target_rad'].clone()
        for lane,running in enumerate(active):
            if running:commands[lane]=self.lanes[lane].observe(packet,diagnostics,lane).to(commands.device)
        return commands
    def vision_execution_report(self):
        return dict(policy_kind=self.policy_kind,real_control_observations=sum(l.input_count for l in self.lanes),
                    encoder_queries=sum(len(l.query_ticks) for l in self.lanes),images_per_query=3,dino_calls=0)


def finish_native_policy(directory,case,pair,rows,plans,reasons,initial,controller,numeric,writer,batch,elapsed):
    from .native_evaluation import stable_grasp
    from .training_resources import atomic_json
    arrays={key:np.stack([row[key] for row in rows]) for key in rows[0]}
    np.savez_compressed(directory/'trace.npz',**arrays);np.savez_compressed(directory/'plans.npz',plans=np.stack(plans))
    writer.flush();numeric.close();n=len(rows);timing=controller.inference_metrics()
    result=dict(**case['spec'],software_complete=True,legal=True,success=bool(reasons['max_successes']),reasons=reasons,steps=n,
                native_lift=bool(arrays['lifted'].any()),native_subgoals=int(arrays['subgoals'].max()),native_alignment=bool(arrays['alignment'].any()),
                checkpoint_sha256=pair['checkpoint_sha256'],complete_policy=pair,policy_kind='vitacformer',policy_ticks=n,
                simulation_step_hz=60,physics_hz=120,plan_hz=controller.execution['planning_hz'],execution=controller.execution,action_control_mode='absolute_joint_position_target_rad',
                strict_native_success=True,contact=stable_grasp(arrays,float(initial['object_pose_w'][0][2])),
                native_inference=timing,expert_permission=False,expert_shadow_computed=False,batch_execution=batch,
                duration_sim_s=n/60.,wall_s=time.perf_counter()-elapsed,
                submitted_target_max_error=float(np.abs(arrays['command']-arrays['target']).max()))
    result.update(execution_command_feedback_max_error=max(controller.feedback_errors),
        actuator_target_max_error=float(np.abs(arrays['actuator_targets']-arrays['target'][:,None]).max()),
        tracking_rmse_rad=float(np.sqrt(np.mean((arrays['joint']-arrays['target'])**2))),
        ever_complete_success=bool(reasons['max_successes']),first_success_tick=n if reasons['max_successes'] else None,
        termination_tick=n,post_success_actions=0,tick_index='1-based completed control transitions',
        wall_profile=dict(through_result_s=time.perf_counter()-elapsed,scope='Overlapping lane lifetime, including final drain; use wave wall for throughput'))
    compared=comparison_timing(controller)
    if compared is not None:
        atomic_json(directory/'comparison_inference_timing.json',compared)
        result['comparison_inference']={k:v for k,v in compared.items() if k not in ('calls','total_wall_s')}
    atomic_json(directory/'native_inference_timing.json',timing);atomic_json(directory/'result.json',result)
    atomic_json(directory/'sensor_query_timestamps.json',dict(execution=controller.execution,queries=controller.sensor_queries))
    np.savez_compressed(directory/'execution_steps.npz',**{k:np.asarray([r[k] for r in controller.execution_rows]) for k in controller.execution_rows[0]})
    return result
