"""Rebuildable frozen DINO feature cache; no student checkpoint dependency."""
import hashlib,json
from pathlib import Path
import torch
from ..dual_data import ROOT,path,sha256
from ..native_data import depth_grid
from ..models.native_vision import NativeDinoSpatial,DINO_REVISION

VERSION='raw_rgbd_dinov2s14_every_control_tick_v1'


def identity(trajectory):
    return dict(version=VERSION,source=trajectory.entry['source_sha256'],episode=trajectory.entry['episode'],
                dino_revision=DINO_REVISION,shape=[3,384,18,32],control_hz=60,rgb_size=[252,448])


def load_or_build(trajectory,directory,device='cuda',*,dino=None,limit=None):
    key=identity(trajectory);n=len(trajectory) if limit is None else min(limit,len(trajectory))
    key['ticks']=n
    filename=path(directory)/(hashlib.sha256(json.dumps(key,sort_keys=True).encode()).hexdigest()+'.pt')
    if filename.exists():
        result=torch.load(filename,map_location='cpu',weights_only=False)
        if result['identity']!=key:raise ValueError('Stale feature cache')
        return result['features']
    dino=NativeDinoSpatial().to(device).eval() if dino is None else dino
    features={k:[] for k in ('patches','depth','time','valid')}
    for t in range(n):
        frame=trajectory.frame(t)
        with torch.no_grad():patch=dino(frame['rgb'].to(device)).cpu()
        features['patches'].append(patch)
        features['depth'].append(depth_grid(frame['depth'],frame['depth_valid']))
        features['time'].append(frame['time']);features['valid'].append(frame['valid'])
    features={k:torch.stack(v) for k,v in features.items()}
    filename.parent.mkdir(parents=True,exist_ok=True)
    tmp=filename.with_suffix('.tmp');torch.save(dict(identity=key,features=features),tmp);tmp.replace(filename)
    return features
