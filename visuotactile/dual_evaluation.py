"""Complete native episodes on fixed, already-opened train/development states.

Privileged diagnostics are read after actions only and never passed to policies.
No HDF5, images or videos are written by this evaluator.
"""
import json
import time
from collections import Counter
import numpy as np
import torch
from .dual_data import path, atomic_json, sha256
from .dual_runtime import CONTROLLER_RUNTIME
from .execution_diagnostics import CommandDiagnostics

VERSION = 'tight_dual_complete_native_v1'
# Registered before training outcomes: these families were opened historically.
OPENED = {'train': tuple(range(28817000, 28817004)),
          'development': tuple(range(291202100, 291202108))}


def specifications(cohort='all'):
    if cohort=='expanded':
        plan=json.loads(path('configs/matched_ab_research.json').read_text())
        from .dual_data import Pool
        pool=Pool();families={str(e['family']) for e in pool.manifest['entries'].values()}
        seeds=plan['development_seeds']
        if len(seeds)!=len(set(seeds)) or set(seeds)&set(plan['sealed_seeds']):raise ValueError('Development identity collision')
        if any(any(f.endswith('_'+str(seed)) for f in families) for seed in seeds):raise ValueError('Development/training family leakage')
        return [dict(identity=f'{group}_{seed}',cohort=group,seed=seed,event_seed=seed+100000) for group,items in [('train',plan['train_seeds']),('development',seeds)] for seed in items]
    if cohort not in ('all', *OPENED):
        raise ValueError('Only fixed already-opened train/development cohorts')
    return [dict(identity=f'{group}_{seed}', cohort=group, seed=seed,
                 event_seed=seed + 100000)
            for group, seeds in OPENED.items() if cohort in ('all', group)
            for seed in seeds]


def failure_stage(metrics):
    if metrics.get('technical_unknown'):return 'technical_unknown'
    if metrics.get('strict_success'): return 'success'
    if not metrics.get('legal', True): return 'illegal_initialization'
    if not metrics['held12']: return 'before_stable_grasp'
    if not metrics['held_near_hole60']: return 'held_before_near60'
    if not metrics['first_native15mm_gate']: return 'near60_before_15mm'
    if not metrics['native_cumulative10_first_subgoal']: return '15mm_before_first_subgoal'
    return 'after_first_subgoal'


class EpisodeMetrics:
    """Small CPU numeric evidence; transitions precede simulator auto-reset."""
    def __init__(self, spec):
        self.spec = spec
        self.rows = []
        self.latencies = []
        self.inference = []
        self.simulation = []
        self.maximum_command_error = 0.
        self.maximum_pd_error = 0.
        self.maximum_clip = 0.
        self.terminal = None
        self.commands = CommandDiagnostics()

    @staticmethod
    def _cpu(value, lane):
        return value[lane].detach().cpu().numpy().copy()

    def observe(self, transition, lane, command, *, cycle_s, inference_s, simulation_s,
                terminated, truncated, controller_diagnostics=None):
        if self.terminal is not None:
            raise ValueError('Terminal lane received another transition')
        tick = int(transition['step_id'][lane])
        if tick != len(self.rows):
            raise ValueError('Skipped, duplicate or auto-reset episode transition')
        before, after = transition['diagnostics_before'], transition['diagnostics_after']
        row = {k: self._cpu(after[v], lane) for k, v in
               [('obj', 'object_pose_w'), ('palm', 'palm_body_pose_w'), ('goal', 'goal_pose_w')]}
        row.update(forces=self._cpu(transition['object_contact_force_w'], lane),
                   key=float(transition['native_keypoints_max_dist'][lane]),
                   before=int(before['successes'][lane]), after=int(after['successes'][lane]),
                   goal_before=self._cpu(before['goal_pose_w'], lane),
                   before_obj=self._cpu(before['object_pose_w'], lane))
        if not all(np.isfinite(v).all() for v in row.values()):
            raise ValueError('Nonfinite privileged evaluation telemetry')
        if controller_diagnostics is not None:
            self.commands.observe(controller_diagnostics,contact=bool(np.linalg.norm(row['forces'],axis=-1).max()>1e-3))
        self.rows.append(row)
        self.latencies.append(float(cycle_s)); self.inference.append(float(inference_s))
        self.simulation.append(float(simulation_s))
        actual = transition['target_after_rad'][lane]
        self.maximum_command_error = max(self.maximum_command_error, float((command - actual).abs().max()))
        pd = transition['actuator_substep_target_rad'][lane]
        self.maximum_pd_error = max(self.maximum_pd_error, float((actual[None] - pd).abs().max()))
        if 'position_requested_rad' in transition:
            self.maximum_clip = max(self.maximum_clip,
                float((transition['position_requested_rad'][lane] - actual).abs().max()))
        if terminated or truncated:
            reasons = {k: bool(v[lane]) for k, v in transition['termination_reasons'].items()}
            if not any(reasons.values()): raise ValueError('Native termination has no native reason')
            self.terminal = dict(terminated=bool(terminated), truncated=bool(truncated), reasons=reasons)

    def result(self):
        if self.terminal is None:
            raise ValueError('Incomplete episode is never a native timeout or success')
        from .vitac_report import metrics_from_inputs
        arrays = {k: np.asarray([r[k] for r in self.rows]) for k in ('obj', 'forces', 'key', 'before', 'after')}
        metrics = metrics_from_inputs(**arrays)
        from .deviation_takeover import DeviationTrigger, profile
        screen = DeviationTrigger(profile('any'), 10**9)
        first_deviation = None
        for tick, row in enumerate(self.rows):
            value = screen.observe(tick, row['obj'], row['palm'], row['forces'],
                keypoint_max_distance_m=row['key'], goal_index_before=row['before'],
                goal_index_after=row['after'], goal_pose_before=row['goal_before'], goal_pose_after=row['goal'])
            if value is not None:
                first_deviation = screen.receipt()
                break
        def latency(values):
            a = np.asarray(values) * 1000
            return dict(mean_ms=float(a.mean()), p50_ms=float(np.quantile(a, .5)),
                        p95_ms=float(np.quantile(a, .95)), maximum_ms=float(a.max()))
        metrics.update(self.spec, legal=True, software_complete=True,
            strict_success=bool(self.terminal['reasons'].get('max_successes', False)),
            terminal=self.terminal, control_ticks=len(self.rows), simulated_seconds=len(self.rows)/60.,
            final_native_subgoals=int(self.rows[-1]['after']), first_observed_deviation=first_deviation,
            deviation_scope='past-only diagnostic screen; no teacher intervention or causal proof',
            latency=dict(complete_cycle=latency(self.latencies), policy=latency(self.inference),
                         environment_step=latency(self.simulation)),
            maximum_command_to_pd_error_rad=self.maximum_command_error,
            maximum_pd_substep_target_error_rad=self.maximum_pd_error,
            maximum_executor_clip_rad=self.maximum_clip,
            controller_commands=self.commands.result())
        metrics['failure_stage'] = failure_stage(metrics)
        return metrics


def summarize(rows):
    output = {}
    for cohort in ('train', 'development', 'all'):
        values = [r for r in rows if cohort == 'all' or r['cohort'] == cohort]
        if not values: continue
        legal = [r for r in values if r.get('legal')]
        names = ('held12', 'held_near_hole60', 'first_native15mm_gate',
                 'native_cumulative10_first_subgoal', 'strict_success')
        output[cohort] = dict(attempts=len(values), legal=len(legal),
            illegal=sum(r.get('legal') is False for r in values),
            technical_unknown=sum(bool(r.get('technical_unknown')) for r in values),
            counts={k: sum(bool(r.get(k)) for r in legal) for k in names},
            rates_all_attempts={k: sum(bool(r.get(k)) for r in legal)/len(values) for k in names},
            rates_legal={k: sum(bool(r.get(k)) for r in legal)/len(legal) if legal else None for k in names},
            held_to_near60=(sum(bool(r.get('held_near_hole60')) for r in legal)/
                sum(bool(r.get('held12')) for r in legal)) if any(r.get('held12') for r in legal) else None,
            failure_stages=dict(Counter(r['failure_stage'] for r in values)),
            terminal_reasons=dict(Counter(k for r in legal for k,v in r['terminal']['reasons'].items() if v)))
    return output


def run_native_batch(env, controller, specs, *, lease, on_episode=None, active=None):
    """Run until every original lane terminates; never count auto-reset episodes."""
    if len(specs) != env.num_envs: raise ValueError('One registered state per lane')
    active = list(range(len(specs))) if active is None else list(active)
    if not active or len(set(active)) != len(active) or any(i < 0 or i >= len(specs) for i in active):
        raise ValueError('Explicit nonempty unique evaluation lane mask required')
    metrics = {lane: EpisodeMetrics(spec) for lane,spec in enumerate(specs)}
    results = []
    # The native clock resets at each subgoal. This bound detects engine bugs;
    # exceeding it raises an error and is never recorded as native timeout.
    guard = int(env.max_episode_length) * (int(env.env_max_goals.max()) + 2) + 4
    for tick in range(guard):
        lease.check(); start = time.perf_counter()
        if torch.cuda.is_available(): torch.cuda.synchronize()
        policy_start = time.perf_counter(); command = controller.act(env.research_packet, active)
        if torch.cuda.is_available(): torch.cuda.synchronize()
        policy_s = time.perf_counter() - policy_start
        sim_start = time.perf_counter()
        _,_,terminated,truncated,_ = env.step(command)
        transition = env.last_transition
        controller.observe_execution(transition, active)
        if torch.cuda.is_available(): torch.cuda.synchronize()
        simulation_s = time.perf_counter()-sim_start; cycle_s = time.perf_counter()-start
        done = []
        for lane in active:
            metrics[lane].observe(transition,lane,command[lane],cycle_s=cycle_s,
                inference_s=policy_s,simulation_s=simulation_s,
                terminated=bool(terminated[lane]),truncated=bool(truncated[lane]),
                controller_diagnostics=getattr(controller,'lanes',{}).get(lane,{}).get('execution_diagnostics'))
            if bool(terminated[lane] | truncated[lane]):
                result=metrics[lane].result(); results.append(result); done.append(lane)
                controller.reset(lane)
                if on_episode: on_episode(result)
        active = [lane for lane in active if lane not in done]
        if not active: return results
    raise RuntimeError('Native episode exceeded native per-goal bound; no complete result')


def full_evaluation(c, *, checkpoint=None, backend_checkpoint=None, device='cuda',
                    cohort='all', num_envs=1, output=None, frontend_only=False):
    """Isolated Kit worker. Its caller starts a fresh process per evaluation."""
    if not 1 <= num_envs <= 12: raise ValueError('Finite 1..12 fixed evaluation lanes')
    from .dual_methods import VISUAL_METHODS,require_known
    from .dual_training import frontend_path
    require_known(c['method'])
    if frontend_only and c['method']=='visual_history_a1':raise ValueError('A1 frontend is a state planner, not a command controller')
    specs = specifications(cohort)
    output = path(output or str(path(c['output'])/'evaluation'))
    if not output.resolve().is_relative_to(path('outputs').resolve()):
        raise ValueError('Evaluation output must remain under outputs/')
    output.mkdir(parents=True,exist_ok=True)
    if (output/'result.json').exists(): raise ValueError('Do not overwrite a complete evaluation')
    frontend = path(checkpoint) if checkpoint else frontend_path(c)
    registration = dict(version=VERSION,controller_runtime=CONTROLLER_RUNTIME,method=c['method'],specifications=specs,
        frontend_sha256=sha256(frontend),frontend_only=bool(frontend_only),num_envs=num_envs,
        selection='registered stage epochs; strict native success primary, stage counts tie breakers; fixed final retained',
        control_hz=60,physics_hz=120,
        rng='native batched event stream; fixed lane count/order, no bitwise serial-batch equivalence claim',
        stage_rule='historical held12/keypoint60/keypoint15/native first subgoal; strict success native max_successes')
    if c['method'] in VISUAL_METHODS and not frontend_only:
        registration['backend_sha256']=sha256(backend_checkpoint or str(path(c['output'])/'backend.pt'))
    if (output/'registration.json').exists() and json.loads((output/'registration.json').read_text())!=registration:
        raise ValueError('Resumed evaluation registration differs')
    atomic_json(output/'registration.json',registration)
    from isaaclab.app import AppLauncher
    app=AppLauncher(headless=True,enable_cameras=True,device='cpu',fast_shutdown=False,
        kit_args='--/renderer/multiGpu/enabled=false --/plugins/carb.tasking.plugin/threadCount=2 --/persistent/physics/numThreads=2 --/app/extensions/fsWatcherEnabled=false').app
    import isaacsimenvs
    from .native_evaluation import make_env,exit_completed_kit_worker
    from .dual_deployment import SensorController,_Lease
    from .narrow_data import configure_direct_reset_lanes
    from .live_collision import clearance
    from scripts.tight_layout_20261116.pilot import reset_configuration
    domain=json.loads(path('configs/tight_state.json').read_text())['domain']
    lease=_Lease(seconds=12*3600)
    # Last short batch is padded, with padded lanes excluded from results.
    lanes=min(num_envs,len(specs));env=make_env(True,lease,num_envs=lanes,scene_queries=True,camera_content_validation=True)
    if abs(env.step_dt-1/60.)>1e-9 or abs(env.cfg.sim.dt-1/120.)>1e-9:
        raise ValueError('Native physics/control rate changed')
    configure_direct_reset_lanes(env,[reset_configuration(domain,specs[i]['seed'],.1) for i in range(lanes)])
    rows=[]
    def completed(row):
        if row.get('padding'): return
        if any(r['identity']==row['identity'] for r in rows):raise ValueError('Duplicate completed evaluation identity')
        rows.append(row)
        atomic_json(output/'progress.json',dict(completed=len(rows),registered=len(specs),summary=summarize(rows)))
        atomic_json(output/(row['identity']+'.json'),row)
        print(json.dumps(dict(event='evaluation_episode',**row)),flush=True)
    try:
        for start in range(0,len(specs),lanes):
            batch=[dict(v) for v in specs[start:start+lanes]]
            reused=[]
            for lane,spec in enumerate(batch):
                existing=output/(spec['identity']+'.json')
                if existing.exists():
                    saved=json.loads(existing.read_text())
                    if saved.get('software_complete'):
                        if any(saved.get(k)!=v for k,v in spec.items()):raise ValueError('Resumed case identity changed')
                        rows.append(saved);reused.append(lane)
            if len(reused)==len(batch):continue
            actual=len(batch)
            while len(batch)<lanes: batch.append(dict(batch[-1],padding=True))
            for lane,spec in enumerate(batch):
                env._direct_lane_reset_configurations[lane]=reset_configuration(domain,spec['seed'],.1)
            env.action_control_mode='native_command_clipped_pre_delay';env.reset(seed=batch[0]['event_seed'])
            env.action_control_mode='absolute_joint_position_target_rad'
            metadata=env.research_metadata();metadata['config']=env.cfg.to_dict()
            controller=SensorController(c,metadata,checkpoint=frontend,device=device,
                backend_checkpoint=backend_checkpoint,feedback=not frontend_only)
            invalid=list(reused)
            for lane,spec in enumerate(batch):
                if lane in reused:continue
                admission=clearance(env,lane=lane)
                if not admission['legal']:
                    invalid.append(lane)
                    if lane<actual: completed(dict(spec,legal=False,software_complete=True,strict_success=False,
                        failure_stage='illegal_initialization',admission=dict(version=admission['version'],minimum_gap_m=admission['minimum_gap_m'])))
            # Illegal lanes are held at reset targets and receive no policy action.
            # Filtered run keeps original batch indexing in the simulator.
            valid_specs=[dict(s,padding=True) if i in invalid else s for i,s in enumerate(batch)]
            if invalid:
                selected=[i for i in range(lanes) if i not in invalid]
                if selected: run_native_batch(env,controller,valid_specs,lease=lease,on_episode=completed,active=selected)
            else: run_native_batch(env,controller,batch,lease=lease,on_episode=completed)
    except Exception as error:
        completed_ids={r['identity'] for r in rows}
        unknown=[dict(spec,legal=None,software_complete=False,technical_unknown=True,failure_stage='technical_unknown',error=repr(error)) for spec in specs if spec['identity'] not in completed_ids]
        atomic_json(output/'technical_unknown.json',dict(attempt_utc=time.time(),rows=unknown,complete_native_episodes=False))
        raise
    result=dict(software_complete=True,version=VERSION,method=c['method'],complete_native_episodes=True,
        frontend_only=frontend_only,registration=registration,episodes=rows,summary=summarize(rows),
        scope='fixed already-opened development; sealed final test untouched; no collection')
    atomic_json(output/'result.json',result)
    print(json.dumps(result),flush=True)
    exit_completed_kit_worker(output)
