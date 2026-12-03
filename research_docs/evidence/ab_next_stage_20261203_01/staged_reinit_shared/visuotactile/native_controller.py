"""Direct native commands and exact execution acknowledgments at every tick."""
import time

import torch

from .action_history import ExecutionHistory
from .native_data import depth_grid, proprio_radians
from .native_data import geometry, object_dimensions, robot_rows
from .models.native_dp import load_policy


class InferenceTimings:
    """Observe call wall time and CUDA-stream intervals without adding a wait.

    CUDA events are resolved only after query says they are complete. Existing
    command/plan CPU transfers retain their original synchronization behavior.
    An unresolved event stays missing rather than triggering synchronization.
    """
    def __init__(self, device):
        self.device = torch.device(device)
        self.rows, self.pending = [], []

    def collect(self):
        pending = []
        for start, end, row in self.pending:
            if end.query(): row['cuda_stream_s'] = start.elapsed_time(end)/1000
            else: pending.append((start, end, row))
        self.pending = pending

    def begin(self, stage, tick):
        self.collect()
        start = torch.cuda.Event(enable_timing=True) if self.device.type == 'cuda' else None
        if start is not None: start.record(torch.cuda.current_stream(self.device))
        return stage, tick, time.perf_counter(), start

    def finish(self, token):
        stage, tick, began, start = token
        end = torch.cuda.Event(enable_timing=True) if start is not None else None
        if end is not None: end.record(torch.cuda.current_stream(self.device))
        row = dict(stage=stage, tick=tick, wall_s=time.perf_counter()-began, cuda_stream_s=None)
        self.rows.append(row)
        if end is not None: self.pending.append((start, end, row))

    @staticmethod
    def summarize(rows):
        from .state_motion import distribution
        return {stage: dict(wall_s=distribution([r['wall_s'] for r in rows if r['stage']==stage]),
            cuda_stream_s=distribution([r['cuda_stream_s'] for r in rows if r['stage']==stage and r['cuda_stream_s'] is not None]))
            for stage in sorted({r['stage'] for r in rows})}

    def report(self):
        self.collect()
        return dict(rows=self.rows, summary=self.summarize(self.rows), pending_cuda_events=len(self.pending),
            timing_scope='Observed call wall times and asynchronous current-CUDA-stream elapsed intervals; no added synchronize/wait; stream intervals include CPU submission gaps, not pure kernel time',
            wall_scope='Native planning includes observation, DINO/depth, history, DDIM and required CPU return; native history-only calls may return before queued CUDA work completes',
            excludes='resource waits, environment stepping/rendering, result serialization', control_dt_changed=False)


class NativeController:
    def __init__(self, saved, metadata, dino=None, device='cuda:0', scheduler_index_mode='legacy', *, first_plan_recorder=None, planning_stride=12):
        from .state_history import trained_continuation_updates
        if trained_continuation_updates(saved) < 1:
            raise ValueError('An untrained native policy cannot control')
        with torch.random.fork_rng(devices=[]):
            self.model = load_policy(saved, device)
        from .inference_planning import validate_planning_stride
        self.planning_stride = validate_planning_stride(planning_stride, self.model.contract)
        self.plan_count = 0
        self.device, self.dino = torch.device(device), dino
        if hasattr(self.model,'frontend_geometry'):
            from .sensor_feedback import OnlineGeometry
            self.frontend_sensor=OnlineGeometry(self.model.frontend_geometry_profile['sensor'],metadata)
        self.first_plan_recorder = first_plan_recorder
        if first_plan_recorder is not None and (self.model.group!='I-HistoryDP'
                or self.model.modality!='G00' or self.model.contract.get('visual_stride')!=1):
            raise ValueError('First-plan forensics requires the explicit every-frame G00 frontend')
        if scheduler_index_mode not in ('legacy','host'):raise ValueError('Unknown inference scheduler index mode')
        self.scheduler_index_mode=scheduler_index_mode
        self.limits = torch.tensor(metadata['joint_limits_rad'][0])
        self.dimensions = object_dimensions(metadata) if self.model.group=='S-NativeDP' else None
        self.position_mode = self.model.contract['action']=='absolute_joint_position_target_rad'
        self.generator = torch.Generator(device=device).manual_seed(self.model.contract.get('sampler_seed',7093))
        self.episode, self.memory, self.plan = None, None, None
        self.execution = ExecutionHistory(1)
        self.next_step = 0
        self.timings = InferenceTimings(self.device)

    @torch.no_grad()
    def prepare_observation(self, packet, diagnostics=None):
        """Update this lane's current sensors/history before optional batched planning."""
        episode, step = int(packet['episode_id'][0]), int(packet['step_id'][0])
        if episode != self.episode:
            if step != 0:
                raise ValueError('Deployment requires an episode start')
            self.episode, self.next_step, self.memory, self.plan = episode, 0, None, None
            self.execution = ExecutionHistory(1)
            self.position_previous = None
            self.plan_count = 0
            self.started = packet['time_s'][0].cpu()
            self.timings = InferenceTimings(self.device)
        if step != self.next_step:
            raise ValueError('Native tick skipped or duplicated')
        measured = self.timings.begin('native_planning' if step%self.planning_stride==0 else 'native_history',step)
        observation_measured = self.timings.begin('robot_history_input',step)
        stamp = packet['time_s'][0].cpu()
        if self.position_mode:
            past=torch.zeros(61)
            if self.position_previous is not None:
                requested,applied,previous_stamp=self.position_previous
                past=torch.cat((requested,applied,(stamp-previous_stamp).float().repeat(2),torch.ones(1)))
        else:
            history = self.execution.context(packet)
            past = torch.cat((history['previous_issued_command'][0], history['previous_delayed_command'][0],
                torch.stack((stamp-history['previous_command_time_s'][0], stamp-history['previous_delayed_time_s'][0])).float(),
                history['action_history_valid'][0, None].float()))
            past = torch.where(history['action_history_valid'][0], past, 0.)
        if self.model.modality:
            from .state_history import controller_proprio
            proprio=controller_proprio(packet,diagnostics,self.limits,'canonical_joint_state_v1')
            if int(packet['task_id'][0])!=0 or bool(packet['goal_valid'][0]):raise ValueError('Unexpected external task command')
        else:proprio = proprio_radians(packet['proprio'][0].cpu(), self.limits)
        robot = robot_rows(proprio[:29], proprio[29:], packet['actuator_target_rad'][0].cpu(), past, stamp-self.started)
        self.last_robot = robot
        self.timings.finish(observation_measured)
        frame = None
        if step % self.model.contract.get('visual_stride',12) == 0:
            frame = dict(time=packet['camera_time_s'][0].to(self.device), valid=packet['camera_valid'][0].to(self.device))
            if self.model.group == 'S-NativeDP':
                if diagnostics is None:
                    raise ValueError('State baseline requires current allowlisted geometry')
                frame['geometry'] = geometry(diagnostics, self.dimensions)[0].to(self.device)
            elif self.model.group == 'I-HistoryDP':
                transfer_measured = self.timings.begin('rgb_transfer',step)
                rgb = packet['image'][0, :, :3].to(self.device)
                self.timings.finish(transfer_measured)
                dino_measured = self.timings.begin('dino_rgb',step)
                frame['patches'] = self.dino(rgb)
                self.timings.finish(dino_measured)
                depth_measured = self.timings.begin('depth_grid_and_transfer',step)
                frame['depth'] = depth_grid(packet['image'][0, :, 3:].cpu(), packet['depth_valid'][0].cpu()).to(self.device)
                self.timings.finish(depth_measured)
            else:
                frame.update(rgb=packet['image'][0, :, :3].to(self.device),
                    depth=packet['image'][0, :, 3:].to(self.device), depth_valid=packet['depth_valid'][0].to(self.device))
        touch=None
        if self.model.modality=='G10':
            from .native_data import tactile_values
            touch=tactile_values(packet['contact_substeps_w_N'][0].cpu(),packet['contact_substeps_local_N'][0].cpu(),
                packet['contact_time_s'][0].cpu(),stamp,packet['contact_valid'][0].cpu()).to(self.device)
        history_measured = self.timings.begin('learned_visual_and_history',step)
        self.memory = self.model.observe(robot.to(self.device), stamp.to(self.device), step, frame, self.memory,tactile=touch)
        self.timings.finish(history_measured)
        estimated=None
        if hasattr(self,'frontend_sensor'):
            sensor_timer=self.timings.begin('frontend_sensor_geometry',step)
            estimated=torch.from_numpy(self.frontend_sensor.packet(packet))[None]
            self.timings.finish(sensor_timer)
        if step % self.planning_stride == 0:
            from .frontend_sensor import fuse
            self.last_condition = fuse(self.model,self.model.condition(self.memory, stamp.to(self.device)),estimated)
        if step==0 and self.first_plan_recorder is not None:
            self.first_plan_recorder.before_sampling(episode,step,dict(
                rgb_input=rgb,depth_input=packet['image'][0,:,3:],depth_valid_input=packet['depth_valid'][0],
                dino_patches=frame['patches'],depth_grid=frame['depth'],robot178=robot,
                normalized_robot178=self.memory.robot[-1][0],visual_tokens=self.memory.frames[-1][0],
                visual_history_state=self.memory.visual,native_history_state=self.memory.native,
                dp_condition512=self.last_condition,observation_time_s=stamp,
                camera_time_s=frame['time'],camera_valid=frame['valid'],camera_frame=packet['camera_frame'][0],
                episode_id=packet['episode_id'][0],step_id=packet['step_id'][0]),self.generator)
        self._pending_observation = (packet, step, measured)
        return self.last_condition if step % self.planning_stride == 0 else None

    @torch.no_grad()
    def finish_plan(self, plan=None):
        packet, step, measured = self._pending_observation
        if step % self.planning_stride == 0:
            if plan is None:raise ValueError('Planning tick requires its newly computed plan')
            self.plan = plan.cpu()
            self.plan_count += 1
            if step==0 and self.first_plan_recorder is not None:
                self.first_plan_recorder.after_sampling(int(packet['episode_id'][0]),self.plan,self.generator)
        elif plan is not None:raise ValueError('Unexpected plan outside a planning tick')
        if self.position_mode:
            from .position_control import bounded_targets
            self.command=bounded_targets(self.plan[:,step%self.planning_stride],self.limits)
        else:
            self.command = self.plan[:, step % self.planning_stride].clamp(-1, 1)
        self.last_packet = packet
        self.next_step += 1
        self.timings.finish(measured)
        del self._pending_observation
        return self.command

    @torch.no_grad()
    def act(self, packet, diagnostics=None):
        condition = self.prepare_observation(packet, diagnostics)
        plan = None
        if condition is not None:
            measured = self.timings.begin('ddim_plan',int(packet['step_id'][0]))
            plan = self.model.predict(condition, self.generator,
                **({'scheduler_index_mode':'host'} if self.scheduler_index_mode=='host' else {}))
            self.timings.finish(measured)
        return self.finish_plan(plan)

    def inference_metrics(self):
        from .inference_planning import planning_profile
        result=dict(self.timings.report(), inference_planning=planning_profile(self.model.contract,self.planning_stride),
                    observed_counts=dict(control_ticks=self.next_step,plans=self.plan_count))
        if hasattr(self,'frontend_sensor'):
            result['frontend_sensor_geometry']=dict(profile=self.model.frontend_geometry_profile,
                deployed_sensor_profile=self.frontend_sensor.config,
                runtime_variant=getattr(self,'sensor_runtime_variant',None),
                calibration=self.frontend_sensor.calibration,rows=self.frontend_sensor.records,
                scope='Actual current RGB-D/FK estimates entering the learned diffusion condition; no truth or expert input')
        return result

    def observe_execution(self, transition):
        if self.position_mode:
            device=self.device if getattr(self,'gpu_pipeline',False) else torch.device('cpu')
            self.position_previous=(self.command[0].to(device).clone(),transition['position_applied_rad'][0].to(device).clone(),self.last_packet['time_s'][0].to(device))
        else:
            self.execution.observe(transition, self.command, self.last_packet['episode_id'], self.last_packet['step_id'])


class ResidualController:
    """One frozen DP tick followed by one independent 60Hz residual tick."""
    def __init__(self,saved,metadata,dino=None,device='cuda:0',scheduler_index_mode='legacy',*,first_plan_recorder=None,planning_stride=12):
        from .compact import sha256
        from .models.native_dp import TargetResidual, LegacyTargetResidual, load_residual
        from .state_history import trained_continuation_updates
        if saved.get('residual_version') not in (TargetResidual.version, LegacyTargetResidual.version) or trained_continuation_updates(saved)<1:
            raise ValueError('Untrained or incompatible target residual')
        config=saved['configuration']
        if sha256(config['base_checkpoint'])!=config['base_sha256']:raise ValueError('Frozen base identity changed')
        base=torch.load(config['base_checkpoint'],map_location='cpu',weights_only=False)
        if base['contract']!=saved['contract']:raise ValueError('Residual/base contract differs')
        from .inference_planning import backend_planning_profile
        self.inference_planning=backend_planning_profile(saved,planning_stride)
        self.base=NativeController(base,metadata,dino,device,scheduler_index_mode=scheduler_index_mode,
            first_plan_recorder=first_plan_recorder,planning_stride=planning_stride)
        self.planning_stride=self.base.planning_stride
        self.model=self.base.model.eval().requires_grad_(False)
        self.residual=load_residual(saved,device).requires_grad_(False)
        from .position_control import validate_execution_environment
        validate_execution_environment(getattr(self.residual,'execution_adapter',None),metadata)
        normalizers=('robot_mean','robot_std','action_scale','action_offset')
        if self.residual.version==TargetResidual.version:
            from pathlib import Path
            path=Path(config.get('residual_statistics_path',''))
            expected_normalization=('u_expert_fresh_train_only_affine_v1' if saved['contract'].get('visual_stride')==1 else 'u_expert_train166_affine_v1')
            if config.get('residual_normalization_identity')!=expected_normalization or not path.is_absolute():
                raise ValueError('New residual requires an explicit common u_expert affine')
            if sha256(path)!=config.get('residual_statistics_sha256'):
                raise ValueError('Residual statistics identity changed')
            statistics=torch.load(path,map_location='cpu',weights_only=False)
            for k in normalizers:
                if not torch.equal(getattr(self.residual,k).detach().cpu(),statistics[k]):
                    raise ValueError('Residual buffer differs from common command statistics')
            # Q nominal keeps its independent reached-configuration affine;
            # every new residual uses command coordinates for plans, deltas,
            # and final u_expert loss. Physical robot observations are shared.
            normalizers=('robot_mean','robot_std')
        for k in normalizers:
            if not torch.equal(getattr(self.model,k),getattr(self.residual,k)):raise ValueError('Residual normalizer differs')
        self.device=self.base.device;self.state=None;self.episode=None
        self.previous_nominal=None
        self.timings=InferenceTimings(self.device)
        self.action_scale_cpu=self.residual.action_scale.detach().cpu()
        self.residual_scales_cpu=self.residual.scales.detach().cpu()
        if config.get('sensor_geometry') is not None:
            from .sensor_feedback import OnlineGeometry
            self.sensor_geometry=OnlineGeometry(config['sensor_geometry'],metadata)

    @torch.no_grad()
    def prepare_feedback(self,packet,diagnostics=None,*,nominal=None):
        from .native_data import residual_visual,remaining_target_plan,residual_batch
        from .position_control import bounded_targets
        episode=int(packet['episode_id'][0]);tick=int(packet['step_id'][0])
        if self.episode!=episode:
            self.state=None;self.episode=episode;self.previous_nominal=None
        if bool(packet['contact_valid'][0]) and (packet['contact_time_s'][0]>packet['time_s'][0]+1e-6).any():
            raise ValueError('Future tactile sample cannot enter residual feedback')
        if tick==0:self.timings=InferenceTimings(self.device)
        measured=self.timings.begin('combined_controller',tick)
        if nominal is None:nominal=self.base.act(packet,diagnostics)
        input_measured=self.timings.begin('backend_input_and_transfer',tick)
        if tick%self.model.contract.get('visual_stride',12)==0:self.visual=residual_visual(self.model,self.base.memory,packet['time_s'][0].to(self.device)).cpu()
        plan=bounded_targets(self.base.plan[0],self.base.limits)[None]
        remaining,valid=remaining_target_plan(plan,tick%self.planning_stride)
        touch={target:packet[source][0].cpu() for source,target in (
            ('contact_substeps_w_N','force_w_N'),('contact_substeps_local_N','force_local_N'),
            ('finger_position_base_m','position_base_m'),('finger_rotation_base','rotation_base'),('contact_time_s','time_s'))}
        record=dict(visual=self.visual,robot=self.base.last_robot[None],plans=remaining,plan_valid=valid[None],
            tactile=touch,tactile_valid=packet['contact_valid'][0].cpu().bool().repeat(2))
        from .models.native_dp import TargetResidual
        if self.residual.version==TargetResidual.version:
            record.update(plan_cursor=torch.tensor([tick%self.planning_stride]),
                previous_nominal=torch.zeros_like(nominal) if self.previous_nominal is None else self.previous_nominal,
                previous_nominal_valid=torch.tensor([self.previous_nominal is not None]))
        if hasattr(self,'sensor_geometry'):
            sensor_time=self.timings.begin('sensor_geometry',tick)
            if hasattr(self,'sensor_geometry_reuse'):
                from .sensor_reuse import current
                value=current(self,episode,tick)
            else:value=self.sensor_geometry.packet(packet)
            record['sensor_geometry']=torch.from_numpy(value)[None]
            self.timings.finish(sensor_time)
        inputs=residual_batch([record],0,1,self.device)
        self.timings.finish(input_measured)
        self._pending_feedback=(packet,nominal,tick,measured)
        return inputs

    @torch.no_grad()
    def finish_feedback(self,inputs,raw,state):
        from .models.native_dp import TargetResidual
        from .position_control import bounded_targets
        packet,nominal,tick,measured=self._pending_feedback
        residual_measured=self.timings.begin('residual_compose',tick)
        self.state=state
        gate=packet['contact_valid'][0].bool()&(packet['contact_w_N'][0].norm(dim=-1).amax()>.1)
        compose_kwargs = (dict(previous=inputs['robot'][:,0,58:87])
            if self.residual.version==TargetResidual.version else {})
        command,delta=self.residual.compose(nominal.to(self.device),raw[:,0],gate.reshape(1).to(self.device),
            self.base.limits.to(self.device),**compose_kwargs)
        self.nominal=nominal;self.delta=delta.cpu();self.contact_gate=bool(gate)
        # This is the base prediction issued at t, separate from the mixed
        # submitted command that the next acknowledgement puts in robot178.
        self.previous_nominal=nominal.detach().cpu().clone()
        self.command=command.cpu();self.plan=self.base.plan
        self.timings.finish(residual_measured)
        proposed_delta=self.delta/self.action_scale_cpu
        admitted_delta=proposed_delta if self.residual.version==TargetResidual.version or bool(gate) else torch.zeros_like(proposed_delta)
        unbounded=nominal+admitted_delta
        self.residual_diagnostics=dict(proposed_rad=proposed_delta,applied_rad=self.command-nominal,
            clip_mask=(unbounded<self.base.limits[:,0])|(unbounded>self.base.limits[:,1]),
            tanh_fraction=self.delta.abs()/self.residual_scales_cpu,
            contact_valid=packet['contact_valid'][0].cpu().bool())
        if getattr(self.residual,'execution_adapter',None) is not None:
            bounded = bounded_targets(unbounded,self.base.limits)
            self.residual_diagnostics.update(execution_projection_rad=self.command-bounded,
                execution_preprojection_target_rad=bounded,
                execution_previous_target_rad=inputs['robot'][:,0,58:87].cpu())
        # Actual submitted mixed targets, never private base targets, become
        # strict-past history after the real environment acknowledgement.
        self.base.command=self.command
        self.timings.finish(measured)
        del self._pending_feedback
        return self.command

    @torch.no_grad()
    def act(self,packet,diagnostics=None):
        inputs=self.prepare_feedback(packet,diagnostics)
        measured=self.timings.begin('residual_forward_compose',int(packet['step_id'][0]))
        raw,state=self.residual(inputs,self.state)
        command=self.finish_feedback(inputs,raw,state)
        self.timings.finish(measured)
        return command

    def observe_execution(self,transition):self.base.observe_execution(transition)

    def inference_metrics(self):
        base=self.base.inference_metrics();residual=self.timings.report()
        rows=base['rows']+residual['rows']
        result=dict(base,inference_planning=self.inference_planning,rows=rows,summary=InferenceTimings.summarize(rows),
            pending_cuda_events=base['pending_cuda_events']+residual['pending_cuda_events'],
            residual_scope='residual_forward_compose includes Transformer/recurrence/composition and original CPU result copies; combined_controller additionally includes nominal and residual input preparation')
        if hasattr(self,'batch_observed_counts'):result['batch_observed_counts']=dict(self.batch_observed_counts)
        if hasattr(self,'sensor_geometry'):
            result['sensor_geometry']=dict(profile=self.sensor_geometry.config,calibration=self.sensor_geometry.calibration,
                rows=self.sensor_geometry.records,scope='Actual RGB-D/FK estimates used by the learned student; no truth or expert input')
            if hasattr(self,'sensor_geometry_reuse'):
                result['sensor_geometry'].update(reused_from_current_frontend=True,
                    reuse_count=self.sensor_geometry_reuse_count,extra_estimator_evaluations=0,
                    timing_scope='Shared frontend estimator timing; duplicate log is not extra computation')
        return result
