"""Optional measured RGB-D/FK geometry in the learned A/B feedback controller.

The estimator receives sensor arrays and static calibration only. Its geometric
condition never consumes native object/goal/stage truth or an expert action.
"""
import copy
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from visuotactile.compact import sha256

VERSION = 'rgbd_fk_geometry_feedback52_v1'
FIELDS = 'ActorBridge fields87:137, lost, min(stale_ticks,60)/60'


def read(path):
    return json.loads(Path(path).read_text())


def profile(cache_root):
    root = Path(cache_root).resolve()
    registration = read(root/'registration.json')
    calibration=read(registration['calibration_source'])
    assets={str(Path(calibration[key]).resolve()):sha256(calibration[key]) for key in ('robot_urdf','object_urdf','hole_urdf')}
    result = dict(version=VERSION, dimension=52, fields=FIELDS,
        cache_root=str(root), completion_sha256=sha256(root/'complete.json'),
        normalization=str(root/'normalization.npz'),
        normalization_sha256=sha256(root/'normalization.npz'),
        calibration=registration['calibration_source'],
        calibration_sha256=registration['calibration_sha256'],
        estimator_sha256=registration['estimator_sha256'],
        bridge_sha256=registration['bridge_sha256'],asset_sha256=assets,
        normalization_clip=10., embedding='52-128-SiLU-128; zero final layer initially',
        fusion='add to current learned feedback before recurrent memory and query',
        allowed_inputs=['image','depth_valid','proprio','actuator_target_rad','episode_id','step_id'],
        uses_expert=False, uses_truth=False)
    if registration.get('estimator_extension') is not None:
        result['estimator_extension']=copy.deepcopy(registration['estimator_extension'])
    validate(result)
    return result


def validate(value):
    if value is None:
        return None
    if (value.get('version') != VERSION or value.get('dimension') != 52
            or value.get('fields') != FIELDS or value.get('normalization_clip') != 10.
            or value.get('uses_expert') is not False or value.get('uses_truth') is not False):
        raise ValueError('Unknown sensor geometry conditioning identity')
    for key in ('normalization','calibration'):
        if sha256(value[key]) != value[key+'_sha256']:
            raise ValueError('Sensor geometry resource changed: '+key)
    for name,key in [('sensor_pose.py','estimator_sha256'),('sensor_expert_bridge.py','bridge_sha256')]:
        if sha256(Path('visuotactile')/name) != value[key]:
            raise ValueError('Sensor estimator code changed: '+name)
    for path,digest in value.get('asset_sha256',{}).items():
        if sha256(path)!=digest:raise ValueError('Sensor CAD/FK asset changed: '+path)
    if value.get('estimator_extension') is not None:
        from .sensor_reinitialization import validate_extension
        validate_extension(value['estimator_extension'])
    return copy.deepcopy(value)


class GeometryEmbedding(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        mean=torch.as_tensor(mean,dtype=torch.float32);std=torch.as_tensor(std,dtype=torch.float32)
        if mean.shape!=(52,) or std.shape!=(52,) or not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std<=0).any():
            raise ValueError('Expected52 finite train-only normalization statistics')
        self.register_buffer('mean',mean.clone());self.register_buffer('std',std.clone())
        self.net=nn.Sequential(nn.Linear(52,128),nn.SiLU(),nn.Linear(128,128))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)

    def forward(self, value):
        if value.shape[-1]!=52 or not torch.isfinite(value).all():
            raise ValueError('Invalid observed sensor geometry')
        return self.net(((value-self.mean)/self.std).clamp(-10.,10.))


def install(model, config):
    config=validate(config)
    if config is None:return model
    if hasattr(model,'sensor_geometry'):
        raise ValueError('Sensor geometry embedding already installed')
    with np.load(config['normalization']) as stats:
        model.sensor_geometry=GeometryEmbedding(stats['mean'],stats['std']).to(model.action_scale.device)
    model.sensor_geometry_profile=config
    model.input_keys=set(model.input_keys)|{'sensor_geometry'}
    return model


def attach_records(records, data, config):
    config=validate(config);root=Path(config['cache_root'])
    if sha256(root/'complete.json')!=config['completion_sha256']:
        raise ValueError('Sensor cache completion identity changed')
    completed=read(root/'complete.json')
    by_id={row['identity']:row for row in completed['episodes']}
    registration=read(root/'registration.json')
    for split in ('train','validation'):
        if registration[split]!=data['splits'][split]:
            raise ValueError('Sensor cache population differs: '+split)
    for identity,record in records.items():
        source=data['entries'][identity];entry=by_id[identity];path=Path(entry['cache'])
        if source['source_sha256']!=entry['source_sha256'] or sha256(path)!=entry['cache_sha256']:
            raise ValueError('Sensor cache source/content differs: '+identity)
        with np.load(path) as value:condition=value['condition'].copy()
        if condition.shape!=(len(record['robot']),52) or not np.isfinite(condition).all():
            raise ValueError('Sensor geometry time alignment differs: '+identity)
        record['sensor_geometry']=torch.from_numpy(condition)
    return dict(episodes=len(records),frames=sum(len(r['robot']) for r in records.values()),
        cache_completion_sha256=config['completion_sha256'],no_truth=True)


def calibrated_metadata(template, metadata, lane=0):
    """Copy static base/camera/encoder metadata; never access reset realizations."""
    value=copy.deepcopy(template)
    for key in ('joint_order','base_position_env','base_orientation_wxyz'):
        value[key]=metadata[key]
    value['joint_limits_rad']=metadata['joint_limits_rad'][lane]
    value['fixed_camera_poses']=[c['pos_env'][lane]+c['quat_ros_wxyz'][lane] for c in metadata['cameras'][:2]]
    value['intrinsics']=[c['intrinsics'][lane] for c in metadata['cameras']]
    value['wrist']=metadata['camera_rig']['wrist']
    return value


class OnlineGeometry:
    def __init__(self, config, metadata, lane=0):
        self.config=validate(config)
        self.calibration=calibrated_metadata(read(config['calibration']),metadata,lane)
        self.episode=None;self.next_tick=0;self.records=[]

    def observe(self, *, image, depth_valid, proprio, actuator_target_rad, episode_id, step_id):
        from visuotactile.sensor_expert_bridge import ActorBridge
        from visuotactile.sensor_pose import RGBDTracker
        start=time.perf_counter();tick=int(step_id);episode=int(episode_id)
        if self.episode!=episode:
            if tick!=0:raise ValueError('Geometry history must start at episode tick0')
            factory=RGBDTracker
            if self.config.get('estimator_extension') is not None:
                from .sensor_reinitialization import ReinitializingTracker
                factory=ReinitializingTracker
            self.bridge=ActorBridge(self.calibration);self.tracker=getattr(self,'tracker_factory',factory)(self.calibration)
            self.episode=episode;self.next_tick=0;self.records=[]
        if tick!=self.next_tick:raise ValueError('Skipped or duplicate geometry observation')
        b=self.bridge;g=b.robot_geometry(proprio)
        obj,hole,quality=self.tracker.update(image,depth_valid,b.camera_poses(g),g,tick)
        attempts=getattr(self.tracker,'reinitializations',[])
        if attempts and attempts[-1]['tick']==tick:
            quality['reinitialization_attempt']=copy.deepcopy(attempts[-1])
        b.advance(obj,hole,tick);goal=b.goal(hole)
        actor=b.build(proprio,actuator_target_rad,obj,goal,g)
        condition=np.r_[actor[87:137],float(quality['lost']),min(quality['stale_ticks'],60)/60.].astype(np.float32)
        if condition.shape!=(52,) or not np.isfinite(condition).all():raise ValueError('Invalid sensor condition')
        self.records.append(dict(tick=tick,episode=episode,condition=condition.tolist(),
            object_est=obj.tolist(),hole_est=hole.tolist(),goal_est=goal.tolist(),
            stage=b.stage,near_count=b.near_count,quality=quality,wall_s=time.perf_counter()-start))
        self.next_tick+=1
        return condition

    def packet(self, packet, lane=0):
        allowed={key:packet[key][lane].detach().cpu().numpy() for key in ('image','depth_valid','proprio','actuator_target_rad')}
        return self.observe(**allowed,episode_id=int(packet['episode_id'][lane]),step_id=int(packet['step_id'][lane]))
