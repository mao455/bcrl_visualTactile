"""FP transfer of Chen-Wendi/ImplicitRDP at ec03623b; see vendor/PROVENANCE.md."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet34
from torchvision.transforms import ColorJitter
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode
from diffusers import DDIMScheduler
from .vendor.transformer_for_diffusion import TransformerForDiffusion
from .vendor.rnn import RNN

VERSION='implicitrdp_fp_rgb3_q29_f15_h16_k6_v1'
HORIZON=16


def letterbox(rgb):
    if rgb.shape[-3:]!=(3,252,448):raise ValueError('Expected original RGB 448x252')
    x=rgb.float()/(255. if rgb.dtype==torch.uint8 else 1.)
    x=F.interpolate(x.reshape(-1,3,252,448),size=(126,224),mode='bilinear',align_corners=False,antialias=True)
    return F.pad(x,(0,0,49,49))


class SlowEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbones=nn.ModuleList([nn.Sequential(*list(resnet34(weights=None,
            norm_layer=lambda c:nn.GroupNorm(c//16,c)).children())[:-2]) for _ in range(3)])
        self.image_projection=nn.ModuleList([nn.Linear(512,768) for _ in range(3)])
        self.q=nn.Linear(29,768);self.force=nn.Linear(15,768)
        self.color=ColorJitter(brightness=.3,contrast=.4,saturation=.5,hue=.08)

    def forward(self,batch):
        rgb=batch['rgb']; b=rgb.shape[0]
        if rgb.shape[1:]!=(2,3,3,252,448):raise ValueError('Two slow observations, three full RGB views')
        tokens=[];valid=[]
        for view,(net,projection) in enumerate(zip(self.backbones,self.image_projection)):
            pixels=letterbox(rgb[:,:,view])
            if self.training:
                angle=float(torch.empty(()).uniform_(-5.,5.))
                # Retain the author's rotation/jitter without cutting off side fingers.
                pixels=TF.rotate(pixels,angle,interpolation=InterpolationMode.BILINEAR,expand=True)
                pixels=F.interpolate(pixels,size=(224,224),mode='bilinear',align_corners=False,antialias=True)
                pixels=self.color(pixels).clamp(0,1)
            encoded=net(pixels).flatten(-2).transpose(1,2)
            tokens.append(projection(encoded).reshape(b,98,768))
            valid.append(batch['slow_camera_valid'][:,:,view,None].expand(-1,-1,49).reshape(b,98))
        tokens += [self.q(batch['slow_q']), self.force(batch['slow_force'])]
        valid += [batch['slow_valid'],batch['slow_force_valid'].any(-1)&batch['slow_valid']]
        out=torch.cat(tokens,1);mask=torch.cat(valid,1)
        if out.shape[1:]!=(298,768):raise AssertionError('Slow token contract changed')
        return torch.where(mask[...,None],out,0.),mask


class ForcePredictionPolicy(nn.Module):
    def __init__(self,statistics=None):
        super().__init__()
        self.slow=SlowEncoder();self.fast=RNN(15,512,1,768)
        self.denoiser=TransformerForDiffusion({'action':{'shape':[44]}},16,n_obs_steps=2,
            cond_dim=768,n_layer=7,n_head=4,n_emb=768,max_cond_tokens=800,p_drop_emb=0.,p_drop_attn=.1,
            time_as_cond=True,obs_as_cond=True,n_cond_layers=0)
        self.scheduler=DDIMScheduler(num_train_timesteps=100,beta_schedule='squaredcos_cap_v2',
            prediction_type='v_prediction',clip_sample=True,set_alpha_to_one=True,steps_offset=0)
        for name,n in [('output',44),('q',29),('force',15)]:
            self.register_buffer(name+'_scale',torch.ones(n));self.register_buffer(name+'_offset',torch.zeros(n))
        if statistics:
            for k,v in statistics.items():
                if hasattr(self,k):getattr(self,k).copy_(torch.as_tensor(v))

    def normalize_inputs(self,batch):
        b=dict(batch)
        b['slow_q']=torch.where(b['slow_valid'][...,None],b['slow_q']*self.q_scale+self.q_offset,0.)
        b['slow_force']=torch.where(b['slow_force_valid'],b['slow_force']*self.force_scale+self.force_offset,0.)
        b['force']=torch.where(b['force_valid'],b['force']*self.force_scale+self.force_offset,0.)
        return b

    def temporal(self,force,valid):
        # Same unidirectional author GRU; invalid/missing timesteps do not advance it.
        hidden=force.new_zeros(1,len(force),512);out=[]
        for tick in range(force.shape[1]):
            step,state=self.fast.rnn(force[:,tick:tick+1],hidden)
            active=valid[:,tick].any(-1)
            hidden=torch.where(active[None,:,None],state,hidden)
            out.append(torch.where(active[:,None],self.fast.fc(hidden[0]),0.))
        return torch.stack(out,1)

    def conditions(self,batch):
        b=self.normalize_inputs(batch);slow,valid=self.slow(b)
        return slow,valid,self.temporal(b['force'],b['force_valid'])

    def forward(self,noisy,timestep,batch,slow=None):
        b=self.normalize_inputs(batch)
        if slow is None:slow=self.slow(b)
        tokens,valid=slow;temporal=self.temporal(b['force'],b['force_valid'])
        # Time token is always available; current action cannot see future forces.
        padding=torch.cat((torch.zeros(len(tokens),1,dtype=torch.bool,device=tokens.device),~valid,
                           ~b['force_valid'].any(-1)),1)
        return self.denoiser(noisy,timestep,cond=tokens,temporal_cond=temporal,memory_padding_mask=padding)

    def loss(self,batch,generator=None):
        target=torch.where(batch['target_valid'],batch['target']*self.output_scale+self.output_offset,0.)
        rand=lambda:torch.randn(target.shape,device=target.device,generator=generator)
        noise=rand();perturbed=noise+.1*rand()
        t=torch.randint(100,(len(target),),device=target.device,generator=generator)
        prediction=self(self.scheduler.add_noise(target,perturbed,t),t,batch)
        velocity=self.scheduler.get_velocity(target,noise,t)
        errors=(prediction-velocity).square();m=batch['target_valid'].float()
        action=(errors[...,:29]*m[...,:29]).sum()/m[...,:29].sum().clamp_min(1)
        force=(errors[...,29:]*m[...,29:]).sum()/m[...,29:].sum().clamp_min(1)
        total=(errors*m).sum()/m.sum().clamp_min(1)
        return total,dict(action=action.detach(),force=force.detach(),valid_channels=m.sum().detach())

    @torch.no_grad()
    def predict(self,batch,noise,slow=None):
        x=noise.clone();self.scheduler.set_timesteps(5,device=x.device)
        if slow is None:slow=self.slow(self.normalize_inputs(batch))
        for t in self.scheduler.timesteps:
            x=self.scheduler.step(self(x,t,batch,slow),t,x,eta=0.).prev_sample
        return (x-self.output_offset)/self.output_scale

    def optimizer(self):
        groups=self.denoiser.get_optim_groups(1e-6)+self.fast.get_optim_groups(1e-6)
        back=list(self.slow.backbones.parameters()); back_ids={id(p) for p in back}
        groups += [dict(params=back,lr=3e-5,weight_decay=1e-6),
                   dict(params=[p for p in self.slow.parameters() if id(p) not in back_ids],weight_decay=1e-6)]
        return torch.optim.AdamW(groups,lr=1e-4,betas=(.95,.999))
