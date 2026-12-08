from dataclasses import dataclass,field
import torch
from torch import nn
from diffusers import DDPMScheduler,DDIMScheduler
from ..models.native_dp import HistoryVision,mlp
from ..models.vendor.conditional_unet1d import ConditionalUnet1D
from ..dual_temporal import masked_group_mse

VERSION='visual_history_b_dino_rgbd_lags12_6_0_q87_h12_k3_v1'


def read_frames(vision,tokens,ages,valid):
    """Independent B rows; skip entirely absent rows before attention."""
    shape=tokens.shape; b=shape[0]
    values=tokens+vision.age(ages[...,None].float())[...,None,:]
    values=values.reshape(b,-1,128)
    padding=~valid[...,None].expand(*valid.shape,48).reshape(b,-1)
    active=~padding.all(-1)
    result=values.new_zeros(b,512)
    if active.any():
        selected=values[active]
        out,_=vision.attention(vision.queries[None].expand(len(selected),-1,-1),selected,selected,
                              key_padding_mask=padding[active],need_weights=False)
        result[active]=out.flatten(1)
    return result


@dataclass
class Memory:
    frames:list=field(default_factory=list)
    visual:torch.Tensor|None=None
    current:torch.Tensor|None=None
    next_tick:int=0


class VisualHistoryPolicy(nn.Module):
    horizon=12;commit=3;output_dim=29
    def __init__(self,statistics=None):
        super().__init__()
        self.vision=HistoryVision();self.visual_gru=nn.GRUCell(512,256)
        self.robot_encoder=mlp(87,256);self.condition_projection=mlp(2048,512)
        self.denoiser=ConditionalUnet1D(input_dim=self.output_dim,global_cond_dim=512,
            diffusion_step_embed_dim=128,down_dims=(256,512,1024),kernel_size=5,n_groups=8,cond_predict_scale=True)
        self.noise=DDPMScheduler(num_train_timesteps=100,beta_schedule='squaredcos_cap_v2',clip_sample=False,prediction_type='sample')
        self.sampler=DDIMScheduler.from_config(self.noise.config)
        for k,n in [('proprio',87),('robot',178)]:
            self.register_buffer(k+'_mean',torch.zeros(n));self.register_buffer(k+'_std',torch.ones(n))
        self.register_buffer('action_scale',torch.ones(self.output_dim));self.register_buffer('action_offset',torch.zeros(self.output_dim))
        if statistics:
            for k,v in statistics.items():
                if hasattr(self,k):getattr(self,k).copy_(torch.as_tensor(v))

    def observe(self,robot,time,tick,frame,memory=None):
        memory=Memory() if memory is None else memory
        if tick!=memory.next_tick:raise ValueError('Each lane requires all real ticks since reset')
        if robot.shape!=(178,):raise ValueError('Shared backend keeps original 178D acquisition contract')
        if (frame['time']>time+1e-6).any():raise ValueError('Future frame')
        token=self.vision(frame['patches'],frame['depth'])
        summary=read_frames(self.vision,token[None],(time-frame['time'])[None],frame['valid'][None])
        memory.visual=self.visual_gru(summary,memory.visual)
        memory.current=(robot[:87]-self.proprio_mean)/self.proprio_std
        memory.frames=(memory.frames+[(tick,token,frame['time'],frame['valid'])])[-13:]
        memory.next_tick+=1
        return memory

    def readout(self,memory,time,*,backend=False):
        offsets=(-2,-1,0) if backend else (-12,-6,0)
        by_tick={f[0]:f for f in memory.frames};now=memory.next_tick-1
        frames=[];ages=[];valid=[]
        for offset in offsets:
            f=by_tick.get(now+offset)
            if f is None:
                frames.append(memory.current.new_zeros(3,48,128));ages.append(time.new_zeros(3))
                valid.append(torch.zeros(3,dtype=torch.bool,device=time.device))
            else:
                frames.append(f[1]);ages.append(time-f[2]);valid.append(f[3])
        frames=torch.stack(frames);ages=torch.stack(ages);valid=torch.stack(valid)
        if backend:return read_frames(self.vision,frames[None],ages[None],valid[None])
        # Three independent four-query reads; never mix the three times here.
        return read_frames(self.vision,frames,ages,valid).reshape(1,1536)

    def condition(self,memory,time):
        return self.condition_projection(torch.cat((self.readout(memory,time),memory.visual,
                                                   self.robot_encoder(memory.current[None])),-1))

    def encode_reference(self,record,features,*,stop=None,start_grad=0,backend=True):
        stop=len(record['time']) if stop is None else stop;memory=None;conditions=[];rear=[]
        for tick in range(stop):
            with torch.set_grad_enabled(self.training and tick>=start_grad):
                frame={k:features[k][tick] for k in ('patches','depth','time','valid')}
                memory=self.observe(record['robot'][tick],record['time'][tick],tick,frame,memory)
                if tick>=start_grad:
                    conditions.append(self.condition(memory,record['time'][tick]))
                    if backend:rear.append(self.readout(memory,record['time'][tick],backend=True))
        return torch.cat(conditions),torch.cat(rear) if backend else None,memory

    def encode(self,record,features,*,stop=None,start_grad=0,backend=True):
        return self.encode_reference(record,features,stop=stop,start_grad=start_grad,backend=backend)

    def encode_vectorized(self,record,features,*,stop=None,start_grad=0,backend=True):
        """Batch independent image/query operations; retain every recurrent tick."""
        if start_grad:
            return self.encode_reference(record,features,stop=stop,start_grad=start_grad)
        n=len(record['time']) if stop is None else stop
        chunks=[]
        for start in range(0,n,16):
            patches=features['patches'][start:min(start+16,n)].float();depth=features['depth'][start:min(start+16,n)].float()
            size=len(patches)
            fused=torch.cat((self.vision.rgb(patches.flatten(0,1)),self.vision.depth(depth.flatten(0,1))),1)
            tokens=torch.nn.functional.avg_pool2d(fused,kernel_size=(3,4),stride=(3,4)).flatten(-2).transpose(1,2)
            chunks.append(tokens.reshape(size,3,48,128)+self.vision.position(self.vision.coordinates)[None,None]+self.vision.camera.weight[None,:,None])
        tokens=torch.cat(chunks);times=record['time'][:n];frame_times=features['time'][:n];valid=features['valid'][:n]
        summaries=read_frames(self.vision,tokens,times[:,None]-frame_times,valid)
        hidden=None;history=[]
        for tick in range(n):
            hidden=self.visual_gru(summaries[tick:tick+1],hidden);history.append(hidden)
        memory=torch.cat(history)
        ticks=torch.arange(n,device=tokens.device)
        def windows(offsets,independent):
            ix=ticks[:,None]+torch.tensor(offsets,device=ticks.device);safe=ix.clamp_min(0)
            mask=valid[safe]&(ix>=0)[...,None]
            ages=times[:,None,None]-frame_times[safe]
            selected=tokens[safe]
            if independent:
                return read_frames(self.vision,selected.flatten(0,1),ages.flatten(0,1),mask.flatten(0,1)).reshape(n,1536)
            return read_frames(self.vision,selected,ages,mask)
        visual=windows((-12,-6,0),True)
        proprio=(record['robot'][:n,:87]-self.proprio_mean)/self.proprio_std
        conditions=self.condition_projection(torch.cat((visual,memory,self.robot_encoder(proprio)),-1))
        state=Memory(frames=[(t,tokens[t],frame_times[t],valid[t]) for t in range(max(0,n-13),n)],visual=hidden,current=proprio[-1],next_tick=n)
        return conditions,windows((-2,-1,0),False) if backend else None,state

    def loss(self,condition,target,valid,generator=None,weight=None):
        clean=torch.where(valid[...,None],target*self.action_scale+self.action_offset,0.)
        noise=torch.randn(clean.shape,device=clean.device,generator=generator)
        t=torch.randint(100,(len(clean),),device=clean.device,generator=generator)
        prediction=self.denoiser(self.noise.add_noise(clean,noise,t),t,global_cond=condition)
        return masked_group_mse(prediction,clean,valid,weight)

    @torch.no_grad()
    def predict(self,condition,noise):
        x=noise.clone();self.sampler.set_timesteps(16,device=x.device)
        for t in self.sampler.timesteps:
            x=self.sampler.step(self.denoiser(x,t,global_cond=condition),t,x,eta=0.).prev_sample
        return (x-self.action_offset)/self.action_scale

    def optimizer(self):
        return torch.optim.AdamW(self.parameters(),lr=1e-4,betas=(.95,.999),weight_decay=1e-6)


class LaneHistory:
    """Per-environment lifecycle, including unequal lengths and individual reset."""
    def __init__(self,model):self.model=model;self.memories={}
    def reset(self,lane):self.memories.pop(lane,None)
    def observe(self,lanes,robots,times,ticks,frames):
        if len(set(lanes))!=len(lanes):raise ValueError('Duplicate lane')
        outputs=[]
        for j,lane in enumerate(lanes):
            frame={k:v[j] for k,v in frames.items()}
            m=self.model.observe(robots[j],times[j],int(ticks[j]),frame,self.memories.get(lane))
            self.memories[lane]=m;outputs.append(self.model.condition(m,times[j]))
        return torch.cat(outputs)
