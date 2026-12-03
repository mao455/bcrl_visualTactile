"""Bounded sensor-state to frozen-expert experiment through the native runner."""
import argparse,copy,json,os,time
from pathlib import Path
import numpy as np
from visuotactile.training_resources import atomic_json
from visuotactile.compact import sha256
PROJECT=Path(__file__).resolve().parents[1]
ROOT=PROJECT/'outputs/visuotactile/run/sensor_expert_20261202_01'

def read(p):return json.loads(Path(p).read_text())

def prepare(name,mode,seeds):
    from scripts.tight_layout_20261116.pilot import reset_configuration,displacement
    root=ROOT/name;root.mkdir(parents=True,exist_ok=False)
    old=read(PROJECT/'outputs/visuotactile/run/tight_machine_review_20261126_01/expert_controls/session.json')
    now=time.time();s={k:copy.deepcopy(old[k]) for k in ['resource_policy','resources','expert_checkpoint','expert_sha256','precision_policy','camera_content_validation','domain','layout']}
    s.update(version='sensor_expert_v1',started_utc=now,deadline=now+8*3600,collection_deadline=now+8*3600,training_deadline=now+8*3600,
             reserve_bytes=16*2**30,resource_root=str(root),owned_worker_roots=[str(root)],authorization='Sensor state estimation feeding frozen local expert; finite development and frozen16, no action learning.')
    specs=[]
    for seed in seeds:
        specs.append(dict(identity=f'{mode}_{seed}',family=f"sensor_{'frozen' if name.startswith('frozen') else 'development'}_{seed}",seed=seed,event_seed=seed+100000,
            split=('frozen_test' if name.startswith('frozen') else 'diagnostic_development'),cohort='fresh',collision_gate='live_collision_mesh_bounds_v1',
            narrow_reset=reset_configuration(s['domain'],seed,.1),layout=dict(s['layout'],translation_xy_m=displacement(s['domain'],.1).tolist())))
    atomic_json(root/'session.json',s);atomic_json(root/'plan.json',dict(mode=mode,specs=specs))
    atomic_json(root/'source_freeze.json',{str(p):sha256(PROJECT/p) for p in ('tools/tight_sensor_expert.py','visuotactile/sensor_expert_bridge.py','visuotactile/sensor_pose.py','visuotactile/state_benchmark.py')})
    job=dict(version='tight_project_job_v1',operation='evaluate',resource_root=str(root),stages=[dict(entry='sensor_expert',args=['worker','--output',str(root)])])
    config=PROJECT/'configs/experiments/sensor_expert_20261202'/f'{name}.json';config.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(config,job)
    if not (ROOT/'registration.json').exists():
        atomic_json(ROOT/'registration.json',dict(created_utc=now,development=list(range(291202100,291202108)),heldout=list(range(291202200,291202216)),
            primary='metric RGB-D color segmentation and CAD surface fitting; sensor-only actor and stage',fallback_maximum=1,
            max_attempts_per_opportunity=3,physical_failures_never_retried=True,expert_checkpoint_sha256=s['expert_sha256']))
    print(config)


def calibration(env):
    m=env.research_metadata();cfg=env.cfg
    from evaluation.problems import PROBLEM_REGISTRY
    from evaluation.objects import NAME_TO_OBJECT
    problem=PROBLEM_REGISTRY['tight_insertion'];obj=NAME_TO_OBJECT[problem.insertion_object_name]
    assert cfg.precise_assembly.goal_mode=='preInsertAndFinal'
    assert list(cfg.domain_randomization.object_scale_noise_multiplier_range)==[1.,1.]
    return dict(robot_urdf=str(cfg.assets.robot_urdf),joint_order=m['joint_order'],joint_limits_rad=m['joint_limits_rad'][0],
        base_position_env=m['base_position_env'],base_orientation_wxyz=m['base_orientation_wxyz'],
        fingertip_links=[env.robot.body_names[i] for i in env._fingertip_body_ids],
        object_scale=list(obj.scale),object_urdf=str(obj.urdf_path),hole_urdf=str(cfg.assets.receptive_urdf),
        object_base_size=cfg.reward.object_base_size,keypoint_scale=cfg.reward.keypoint_scale,fixed_size=list(cfg.reward.fixed_size),
        fixed_size_keypoint_reward=cfg.reward.fixed_size_keypoint_reward,clip_obs=cfg.obs.clamp_abs_observations,
        insert_poses_xyzw=problem.insert_pose_rel_receptive,insertion_tolerance_m=cfg.precise_assembly.insertion_success_tolerance*cfg.reward.keypoint_scale,
        success_steps=cfg.termination.success_steps,force_consecutive_near_goal_steps=cfg.termination.force_consecutive_near_goal_steps,
        fixed_camera_poses=[c['pos_env'][0]+c['quat_ros_wxyz'][0] for c in m['cameras'][:2]],
        intrinsics=[c['intrinsics'][0] for c in m['cameras']],wrist=m['camera_rig']['wrist'],
        static_prior_scope='CAD dimensions, insertion relative poses, fixed robot base, fixed cameras and hand-eye only; no reset/object/hole/goal realization')


def worker(root):
    import torch
    from tools.tight_state import environment
    from visuotactile import state_benchmark
    from visuotactile.position_control import ExpertPositionBridge
    from visuotactile.native_evaluation import exit_completed_kit_worker
    from visuotactile.sensor_expert_bridge import ActorBridge
    from scripts.tight_layout_20261116.pilot import geometry
    from tools.tight_machine_review import watchdog
    torch.set_num_threads(2);root=Path(root);plan=read(root/'plan.json');s=read(root/'session.json');watchdog(root)
    for p,digest in read(root/'source_freeze.json').items():
        if sha256(PROJECT/p)!=digest:raise RuntimeError('Frozen source changed: '+p)
    app,env,player,lease=environment(root,evaluation=False,startup_diagnostics=True)
    atomic_json(root/'initialization.json',dict(utc=time.time(),pid=os.getpid()))
    env.speed_config=dict(ExpertPositionBridge.speed_scheme)
    original_prepare=state_benchmark.prepare;original_action=player.get_action
    current={};rows=[]
    def observed_prepare(env,isolated,spec,source,output):
        result=original_prepare(env,isolated,spec,source,output);geometry(env,output)
        c=calibration(env);atomic_json(output/'sensor_calibration.json',c)
        current.clear();current.update(output=output,bridge=ActorBridge(c),tick=0,records=[])
        if plan['mode']=='estimate':
            from visuotactile.sensor_pose import RGBDTracker
            current['tracker']=RGBDTracker(c)
        return result
    state_benchmark.prepare=observed_prepare
    def action(actor,is_deterministic=True):
        b=current['bridge'];tick=current['tick'];out=current['output'];packet=env.research_packet
        prop=packet['proprio'][0].cpu().numpy();target=packet['actuator_target_rad'][0].cpu().numpy()
        if tick in (0,60,120,240,400):
            data={k:packet[k][0].cpu().numpy() for k in ('image','depth_valid','camera_pose_w','camera_time_s','proprio','actuator_target_rad')}
            np.savez_compressed(out/f'sensors_{tick:04d}.npz',**data)
        if plan['mode']=='positive':
            if tick in (0,60,120):
                from isaacsimenvs.tasks.play.utils.obs_utils import build_observations
                d=env._diagnostics();dr=env.cfg.domain_randomization
                keys=['use_object_state_delay_noise','use_obs_delay','joint_velocity_obs_noise_std'];previous=[getattr(dr,k) for k in keys]
                try:
                    for k in keys:setattr(dr,k,False if k.startswith('use_') else 0.)
                    native=build_observations(env)['policy'][0].cpu().numpy()
                finally:
                    for k,v in zip(keys,previous):setattr(dr,k,v)
                obj=d['object_pose_w'][0].cpu().numpy();goal=d['goal_pose_w'][0].cpu().numpy()
                origin=env.scene.env_origins[0].cpu().numpy();obj[:3]-=origin;goal[:3]-=origin
                reconstructed=b.build(prop,target,obj,goal)
                diff=np.abs(reconstructed-native);off=0;errors={}
                from visuotactile.sensor_expert_bridge import FIELDS
                for name,size in FIELDS:errors[name]=float(diff[off:off+size].max());off+=size
                st=copy.deepcopy(player.states);rng=torch.get_rng_state()
                aa=torch.cat((torch.from_numpy(reconstructed[None]),player.intr_reward_coef_embd),-1)
                ab=torch.cat((torch.from_numpy(native[None]),player.intr_reward_coef_embd),-1)
                ac=original_action(aa,is_deterministic=True);player.states=copy.deepcopy(st);torch.set_rng_state(rng)
                bc=original_action(ab,is_deterministic=True);player.states=st;torch.set_rng_state(rng)
                current['records'].append(dict(tick=tick,fields_max_abs=errors,action_max_abs=float((ac-bc).abs().max()),
                    diagnostic='truth geometry, clean bridge/native builder, equal recurrent memory; not perception success'))
                atomic_json(out/'bridge_parity.json',current['records'])
            command=original_action(actor,is_deterministic=is_deterministic)
        else:
            command=original_action(actor,is_deterministic=is_deterministic)
            # Diagnostic truth is read only after the action has been fixed.
            d=env._diagnostics();record=current.pop('pending_record')
            record.update(command=command[0].tolist(),object_truth=d['object_pose_w'][0].tolist(),
                hole_truth=d['hole_pose_w'][0].tolist(),goal_truth=d['goal_pose_w'][0].tolist())
            current['records'].append(record)
            if tick%30==0:atomic_json(out/'estimate_progress.json',dict(tick=tick,wall_s=record['wall_s'],quality=record['quality']))
        current['tick']+=1
        return command
    def sensor_actor(packet):
        # Only this whitelist crosses into the estimator/controller.
        start=time.perf_counter();b=current['bridge'];tick=current['tick']
        prop=packet['proprio'][0].cpu().numpy();target=packet['actuator_target_rad'][0].cpu().numpy()
        g=b.robot_geometry(prop);poses=b.camera_poses(g)
        obj,hole,quality=current['tracker'].update(packet['image'][0].cpu().numpy(),packet['depth_valid'][0].cpu().numpy(),poses,g,tick)
        b.advance(obj,hole,tick);goal=b.goal(hole);estimated=b.build(prop,target,obj,goal,g)
        current['pending_record']=dict(tick=tick,object_est=obj.tolist(),hole_est=hole.tolist(),goal_est=goal.tolist(),
            stage=b.stage,near_count=b.near_count,actor=estimated.tolist(),wall_s=time.perf_counter()-start,quality=quality,
            camera_time_s=packet['camera_time_s'][0].tolist(),control_time_s=float(packet['time_s'][0]))
        return torch.from_numpy(estimated[None])
    player.get_action=action
    for spec in plan['specs']:
        result=state_benchmark.trial(env,lease,root/spec['identity'],spec,{},player,s['expert_checkpoint'],
            expert_speed=dict(ExpertPositionBridge.speed_scheme),video=True,capture_dataset=False,
            actor_observation_provider=sensor_actor if plan['mode']=='estimate' else None)
        if plan['mode']=='estimate':atomic_json(current['output']/'estimates.json',current['records'])
        rows.append(result);atomic_json(root/'results.json',rows)
    atomic_json(root/'result.json',dict(software_complete=True,utc=time.time(),rows=rows))
    exit_completed_kit_worker(root)


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','worker']);p.add_argument('--output',type=Path)
    p.add_argument('--name');p.add_argument('--mode',choices=['positive','estimate']);p.add_argument('--seeds',type=int,nargs='+')
    a=p.parse_args()
    if a.command=='prepare':prepare(a.name,a.mode,a.seeds)
    else:worker(a.output)
if __name__=='__main__':main()
