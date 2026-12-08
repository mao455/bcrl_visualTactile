"""Loss-only privileged after-transition context; never an observation input."""
import copy,hashlib,json,math
from pathlib import Path
import torch
from ..dual_data import ROOT,path
from ..dual_temporal import action_windows
from ..state_image_loss import GeometryObjective,PALM_LOSS_ID,geometry_loss_context
from ..geometry_sampling import profile,_quotas

POSITION=.3342396121814294
ROTATION=.029946394754032265
HAND=2.355370821894758e-6
SAMPLING='unique_phase_half_inverse_inclusion_v1'
DEFAULT_LOSS=dict(position=POSITION,rotation=ROTATION,hand_geometry=HAND,geometry_commit=3,sampling=SAMPLING)
ACCEPTANCE='assets/calibrations/10ff0ce6d568176a2d2364645f90aa1eb11ef5cf81757b75ffc3fbf1e8d8a50e.json'
LIVE='assets/calibrations/6a776b39519a508783e9920449a5b9bfd3b8ef9369773b5d9c4f026bb1b6ab38.json'


def geometry_metadata(metadata,acceptance):
    """Resolve historical asset locations without changing recorded provenance.

    Only the exact accepted robot/object bytes may replace a historical path.
    The collision loader separately verifies every mesh and cooked hull hash.
    """
    resolved=copy.deepcopy(metadata)
    assets=resolved['config']['assets']
    for key in ('robot_urdf','object_urdf'):
        source=Path(assets[key]);candidate=path(source)
        if 'assets' in source.parts:
            local=(ROOT/Path(*source.parts[source.parts.index('assets'):])).resolve()
            if local.is_relative_to((ROOT/'assets').resolve()) and local.is_file():candidate=local
        digest=hashlib.sha256(candidate.read_bytes()).hexdigest()
        if digest!=acceptance['asset_sha256'][key]:
            raise ValueError(f'Geometry asset hash mismatch: {key}')
        assets[key]=str(candidate)
    return resolved


class ReachedObjective:
    def __init__(self,metadata,loss_config=None):
        self.config=dict(DEFAULT_LOSS)
        if loss_config is not None:
            if set(loss_config)-set(DEFAULT_LOSS):raise ValueError('Unknown reached loss configuration')
            self.config.update(loss_config)
        for key in ('position','rotation','hand_geometry'):
            value=self.config[key]
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
                raise ValueError(f'Invalid reached loss coefficient: {key}')
        self.commit=self.config['geometry_commit']
        if type(self.commit) is not int or not 1<=self.commit<=12:raise ValueError('geometry_commit must be in 1..12')
        if self.config['sampling']!=SAMPLING:raise ValueError('Unsupported reached geometry sampling')
        acceptance=json.loads(path(ACCEPTANCE).read_text())
        if acceptance['hand_geometry_weight']!=HAND:raise ValueError('Original calibrated coefficient changed')
        self.original=GeometryObjective(geometry_metadata(metadata,acceptance),mode=PALM_LOSS_ID,commit=self.commit)
        if self.config['hand_geometry']:
            self.original.enable_hand_geometry(json.loads(path(LIVE).read_text())['inventory'],acceptance,
                loss_kind='hand_surface_soft_hinge_v1',penetration_tolerance_m=.001,contact_tolerance_m=.002)
        self.contexts={}

    def visit(self,tr,anchors,weights,*,seed,epoch,visit):
        if tr.identity not in self.contexts:
            entry=dict(tr.entry,path=str(tr.source))
            self.contexts[tr.identity]=geometry_loss_context(entry,sampling_profile=profile(commit=self.commit))
        context=self.contexts[tr.identity]
        _,valid,ix=action_windows(tr.data,anchors,12)
        commit=valid&(torch.arange(12)[None]<self.commit)
        counts=torch.zeros(len(tr));counts.scatter_add_(0,ix[commit],torch.ones(int(commit.sum())))
        fk_weight=torch.where(commit,1/counts[ix.clamp(0,len(tr)-1)].clamp_min(1),0.)
        # Unique source configurations, stratified half-sample. Inverse inclusion
        # probabilities preserve the global source-action mean in expectation.
        payload=f'{seed}:{tr.identity}:{epoch}:{visit}:reached_geometry_v1'
        generator=torch.Generator().manual_seed(int(hashlib.sha256(payload.encode()).hexdigest()[:15],16))
        phases=context['sampling_phase'][anchors];groups={int(p):int((phases==p).sum()) for p in phases.unique()}
        quotas=_quotas(groups,max(len(groups),math.ceil(len(anchors)/2)),generator)
        selected=torch.zeros_like(valid);importance=torch.zeros_like(weights)
        for phase,count in quotas.items():
            rows=(phases==phase).nonzero().flatten();chosen=rows[torch.randperm(len(rows),generator=generator)[:count]]
            selected[chosen,0]=True;importance[chosen,0]=len(rows)/count
        return dict(objective=self,context=context,index=ix.clamp(0,len(tr)-1),fk_weight=fk_weight,
                    selected=selected,importance=importance,weight=weights,
                    receipt=dict(selected_source_ticks=anchors[selected[:,0]].tolist(),phase_population=groups,
                                 phase_samples=quotas,seed_payload=payload))

    def loss(self,prediction,truth,valid,scale,offset,context):
        device=prediction.device;mass=(context['weight'].to(device)*valid).sum().clamp_min(1e-12)
        weights=context['fk_weight'].to(device);keep=(weights>0)&valid
        physical=(prediction-offset)/scale
        position=prediction.sum()*0.;orientation=position
        if keep.any() and (self.config['position'] or self.config['rotation']):
            xyz,rotation=self.original.palm_fk(physical[keep])
            with torch.no_grad():tx,tr=self.original.palm_fk(truth[keep])
            position=(((xyz[:,0]-tx[:,0]).square().sum(-1))*weights[keep]).sum()/mass
            orientation=(.5*(rotation[:,0]-tr[:,0]).square().sum((-2,-1))*weights[keep]).sum()/mass
        selected=context['selected'].to(device)&valid
        hand=prediction[...,7:].sum()*0.
        if self.config['hand_geometry'] and selected.any():
            ix=context['index'][selected.cpu()]
            values,_=self.original.hand_geometry.per_configuration(physical[selected],
                **{k:context['context'][k][ix].to(device) for k in ('object_pose_base','contact_mask','stage')})
            hand=(values*context['importance'].to(device)[selected]).sum()/mass
        return self.config['position']*position+self.config['rotation']*orientation+self.config['hand_geometry']*hand,dict(position=float(position.detach()),rotation=float(orientation.detach()),hand_geometry=float(hand.detach()))


def slice_context(value,start,stop):
    return {k:(v[start:stop] if k in ('index','fk_weight','selected','importance','weight') else v) for k,v in value.items()}
