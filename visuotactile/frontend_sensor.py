"""Optional sensor-estimated geometry in A/B diffusion planning conditions.

Only RGB-D, encoder/FK, current actuator targets and static calibration feed the
existing independent tracker. Original A/B action labels, DDIM and affine stay
unchanged. This module never receives simulator object/goal/stage truth.
"""
import copy,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .sensor_feedback import profile as sensor_profile,validate as validate_sensor,attach_records

VERSION='rgbd_fk_geometry_front_condition52_v1'

def profile(cache):
    return dict(version=VERSION,sensor=sensor_profile(cache),input_dimension=52,
        output_dimension=512,initialization_seed=2026120301,
        embedding='52-128-SiLU-512; zero final layer at initialization',
        fusion='add current estimated geometry to original512 diffusion condition',
        observation_clock='Tracker advances on every actual control observation from tick0',
        labels_unchanged=True,uses_expert=False,uses_truth=False)

def validate(config):
    if config is None:return None
    expected=profile(config['sensor']['cache_root'])
    if config!=expected:raise ValueError('Frontend geometry identity differs')
    validate_sensor(config['sensor'])
    return copy.deepcopy(config)

def load(root):
    path=Path(root)/'frontend_sensor_geometry.json'
    return validate(json.loads(path.read_text())) if path.exists() else None

class FrontGeometry(nn.Module):
    def __init__(self,mean,std):
        super().__init__()
        mean=torch.as_tensor(mean,dtype=torch.float32);std=torch.as_tensor(std,dtype=torch.float32)
        if mean.shape!=(52,) or std.shape!=(52,) or not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std<=0).any():
            raise ValueError('Expected finite train-only52 geometry affine')
        self.register_buffer('mean',mean.clone());self.register_buffer('std',std.clone())
        self.net=nn.Sequential(nn.Linear(52,128),nn.SiLU(),nn.Linear(128,512))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,geometry):
        if geometry.shape[-1]!=52 or not torch.isfinite(geometry).all():
            raise ValueError('Invalid estimated planning geometry')
        return self.net(((geometry-self.mean)/self.std).clamp(-10.,10.))

def install(model,config):
    config=validate(config)
    if config is None:return model
    if hasattr(model,'frontend_geometry'):raise ValueError('Frontend geometry already installed')
    if model.group!='I-HistoryDP' or model.modality!='G00' or model.horizon not in (12,24):
        raise ValueError('Frontend geometry requires complete continuous A/B')
    with np.load(config['sensor']['normalization']) as values:
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count())) if torch.cuda.is_initialized() else []):
            torch.manual_seed(config['initialization_seed'])
            embedding=FrontGeometry(values['mean'],values['std'])
    model.frontend_geometry=embedding.to(next(model.parameters()).device)
    model.frontend_geometry_profile=config
    return model

def attach(records,data,config):
    config=validate(config)
    if config is not None:return attach_records(records,data,config['sensor'])
    return None

def fuse(model,condition,geometry):
    if not hasattr(model,'frontend_geometry'):return condition
    if geometry is None or condition.ndim!=2 or geometry.shape!=(len(condition),52):
        raise ValueError('Current estimated geometry must match each planning condition')
    return condition+model.frontend_geometry(geometry.to(condition.device))
