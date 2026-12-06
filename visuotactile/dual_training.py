"""Finite, resumable trainers for the two separate Tight-Insertion methods."""
import copy,hashlib,json,math,random
from collections import OrderedDict
from pathlib import Path
import numpy as np
import torch
from .dual_data import Pool,ROOT,path,sha256,atomic_json
from .dual_temporal import action_windows,overlap_weights
from .native_data import limits_affine
from .models.vendor.ema_model import EMAModel


def move(value,device):
    if isinstance(value,dict):return {k:move(v,device) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return type(value)(move(v,device) for v in value)
    return value.to(device) if isinstance(value,torch.Tensor) else value


def model_version(method):
    if method=='implicitrdp_fp':
        from .implicitrdp_fp import VERSION
    elif method=='visual_history_b':
        from .visual_history_b import VERSION
    else:raise ValueError('Unknown method')
    return VERSION


def load_config(config):
    c=json.loads(path(config).read_text())
    if c['model_version']!=model_version(c['method']):raise ValueError('Model version mismatch')
    if not path(c['output']).resolve().is_relative_to(ROOT/'outputs'):raise ValueError('Run output must be inside outputs/')
    return c


def prepare(c):
    pool=Pool(c['manifest']);method=c['method'];robots=[];actions=[];qs=[];forces=[];outputs=[];masks=[]
    for i in pool.ids('train'):
        trajectory=pool.trajectory(i);d=trajectory.data;m=d['supervision_mask']
        robots.append(d['robot']);actions.append(d['u'][m]);qs.append(d['q'])
        forces.append((d['force'],d['force_valid']))
        if method=='implicitrdp_fp':
            anchors=m.nonzero().flatten();u,valid,index=action_windows(d,anchors,16,offset=-1)
            nxt=index+1;safe=nxt.clamp(0,len(trajectory)-1)
            fv=d['force_valid'][safe]&valid[...,None]&(nxt<len(trajectory))[...,None]&(nxt>=0)[...,None]
            outputs.append(torch.cat((u-d['q'][anchors,None],d['force'][safe]),-1).flatten(0,1))
            masks.append(torch.cat((valid[...,None].expand(-1,-1,29),fv),-1).flatten(0,1))
    robot=torch.cat(robots);u=torch.cat(actions)
    stats={}
    if method=='visual_history_b':
        stats.update(robot_mean=robot.mean(0),robot_std=robot.std(0).clamp_min(1e-5),
            proprio_mean=robot[:,:87].mean(0),proprio_std=robot[:,:87].std(0).clamp_min(1e-5))
        stats['action_scale'],stats['action_offset']=limits_affine(u)
    else:
        stats['q_scale'],stats['q_offset']=limits_affine(torch.cat(qs))
        for name,values,valid in [('force',torch.cat([f[0] for f in forces]),torch.cat([f[1] for f in forces])),
                                  ('output',torch.cat(outputs),torch.cat(masks))]:
            scales=[];offsets=[]
            for axis in range(values.shape[-1]):
                v=values[:,axis][valid[:,axis]]
                if not len(v):s,o=torch.tensor(1.),torch.tensor(0.)
                else:s,o=limits_affine(v[:,None]);s,o=s[0],o[0]
                scales.append(s);offsets.append(o)
            stats[name+'_scale']=torch.stack(scales);stats[name+'_offset']=torch.stack(offsets)
    value=dict(version=c['model_version'],manifest_sha256=sha256(c['manifest']),
               statistics={k:v.tolist() for k,v in stats.items()},source='train only; no validation/final-test statistics')
    atomic_json(c['statistics'],value)
    return value


def statistics(c):
    p=path(c['statistics'])
    if not p.exists():prepare(c)
    value=json.loads(p.read_text())
    if value['version']!=c['model_version'] or value['manifest_sha256']!=sha256(c['manifest']):
        raise ValueError('Statistics identity differs; run prepare explicitly')
    return value['statistics']


def make_model(c):
    stats=statistics(c)
    if c['method']=='implicitrdp_fp':
        from .implicitrdp_fp import ForcePredictionPolicy
        model=ForcePredictionPolicy(stats)
    else:
        from .visual_history_b import VisualHistoryPolicy
        model=VisualHistoryPolicy(stats)
    if c.get('compile_backend'):compile_denoiser(model,c['compile_backend'])
    return model


def compile_denoiser(model,backend='inductor'):
    """In-place compilation preserves strict state-dict names and model dimensions."""
    if backend not in ('inductor','eager'):raise ValueError('Unsupported compiler backend')
    model.denoiser.compile(backend=backend,fullgraph=True)
    return model


def identity(c,stage):
    # Smoke and formal identities cannot be exchanged by editing a single limit.
    return dict(config=c,stage=stage,manifest_sha256=sha256(c['manifest']),statistics_sha256=sha256(c['statistics']))


def rng_state():
    return dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                numpy=np.random.get_state(),python=random.getstate())


def restore_rng(s):
    torch.set_rng_state(s['torch']);np.random.set_state(s['numpy']);random.setstate(s['python'])
    if s['cuda']:torch.cuda.set_rng_state_all(s['cuda'])


def save(file,payload):
    file=path(file);file.parent.mkdir(parents=True,exist_ok=True);tmp=file.with_suffix('.tmp')
    torch.save(payload,tmp);tmp.replace(file)


def train(c,*,resume=None,max_updates=None,stage='frontend',device='cuda'):
    if max_updates is not None and (type(max_updates) is not int or max_updates<1):raise ValueError('Positive finite update cap required')
    if stage=='backend':return train_backend(c,resume=resume,max_updates=max_updates,device=device)
    if not resume and (path(c['output'])/'frontend.pt').exists():raise FileExistsError('Existing run requires explicit --resume')
    torch.manual_seed(c['seed']);np.random.seed(c['seed']);random.seed(c['seed'])
    pool=Pool(c['manifest']);model=make_model(c).to(device).train();opt=model.optimizer()
    averaged=copy.deepcopy(model).eval().requires_grad_(False);ema_class=EMAModel
    if c['method']=='implicitrdp_fp':
        from .implicitrdp_fp.vendor.ema_model import EMAModel as ema_class
    ema=ema_class(averaged,power=.75)
    fingerprint=identity(c,stage);epoch=position=updates=0;deck=None
    ids=pool.ids('train')[:c.get('smoke_trajectories',len(pool.ids('train')))]
    base=[]
    if c['method']=='implicitrdp_fp':
        for i in ids:base += [(i,int(t)) for t in pool.records[i]['supervision_mask'].nonzero().flatten()]
    else:base=ids
    batch=c['effective_batch'];total_steps=c['epochs']*math.ceil(len(base)/batch)
    def learning_rate_factor(step):
        if c['method']!='implicitrdp_fp':return 1.
        warm=min((step+1)/c['warmup_updates'],1.)
        progress=min(max(step-c['warmup_updates'],0)/max(total_steps-c['warmup_updates'],1),1.)
        return warm*.5*(1+math.cos(math.pi*progress))
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,learning_rate_factor)
    exposure={i:{k:torch.zeros(len(pool.records[i]['time']),dtype=torch.long) for k in ('first_slot','future_slot','optimizer_updates')} for i in ids}
    if resume:
        saved=torch.load(path(resume),map_location=device,weights_only=False)
        if saved['identity']!=fingerprint:raise ValueError('Resume configuration/data/model identity mismatch')
        model.load_state_dict(saved['model'],strict=True);averaged.load_state_dict(saved['ema'],strict=True)
        opt.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler']);restore_rng(move(saved['rng'],'cpu'))
        epoch=saved['epoch'];position=saved['position'];updates=saved['updates'];deck=saved['deck']
        exposure=move(saved['exposure'],'cpu');ema.optimization_step=updates
    cache=OrderedDict();started_updates=updates;last_report={}
    def trajectory(i):
        if i not in cache:
            cache[i]=pool.trajectory(i)
            if len(cache)>2:cache.popitem(last=False)
        return cache[i]
    def snapshot():
        save(path(c['output'])/'frontend.pt',dict(identity=fingerprint,model=model.state_dict(),ema=averaged.state_dict(),
            optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),rng=rng_state(),epoch=epoch,position=position,
            deck=deck,updates=updates,exposure=exposure,report=last_report))
    while epoch<c['epochs']:
        if deck is None:deck=torch.randperm(len(base)).tolist();position=0
        selected=[base[x] for x in deck[position:position+batch]]
        opt.zero_grad(set_to_none=True);loss_value=0.;micro=c['microbatch']
        if c['method']=='implicitrdp_fp':
            from .implicitrdp_fp.data import sample,collate
            channel_mass=0
            for i,t in selected:
                d=trajectory(i).data;_,vm,ix=action_windows(d,[t],16,offset=-1)
                nxt=ix+1;fv=d['force_valid'][nxt.clamp(0,len(d['time'])-1)]&vm[...,None]&(nxt<len(d['time']))[...,None]&(nxt>=0)[...,None]
                channel_mass+=int(vm.sum())*29+int(fv.sum())
            for start in range(0,len(selected),micro):
                part=selected[start:start+micro]
                value=collate([sample(trajectory(i),t) for i,t in part],device)
                loss,parts=model.loss(value);factor=float(value['target_valid'].sum())/channel_mass
                (loss*factor).backward();loss_value+=float(loss.detach())*factor
                last_report={k:float(v) for k,v in parts.items()}
            touched={}
            for i,t in selected:
                exposure[i]['first_slot'][t]+=1
                _,valid,index=action_windows(trajectory(i).data,[t],16,offset=-1)
                source=index[valid];future=source[source!=t]
                exposure[i]['future_slot'].scatter_add_(0,future,torch.ones_like(future))
                touched.setdefault(i,set()).update(source.tolist())
            for i,ticks in touched.items():exposure[i]['optimizer_updates'][list(ticks)]+=1
        else:
            from .visual_history_b.features import load_or_build
            for i in selected:
                tr=trajectory(i);d=move(tr.data,device)
                limit=c.get('smoke_ticks');features=move(load_or_build(tr,path(c['output'])/'features',device,limit=limit),device)
                stop=len(features['time']);conditions,_,_=model.encode(d,features,stop=stop)
                anchors,weights,counts=overlap_weights(tr.data,12)
                keep=anchors<stop;anchors=anchors[keep];weights=weights[keep]
                # Each original source action has total weight one per full visit.
                denominator=weights.sum().to(device)
                for j in range(0,len(anchors),micro):
                    a=anchors[j:j+micro];truth,valid,_=action_windows(tr.data,a,12)
                    w=weights[j:j+micro].to(device);mass=(w*valid.to(device)).sum()
                    loss=model.loss(conditions[a.to(device)],truth.to(device),valid.to(device),weight=w)
                    factor=mass/denominator/len(selected)
                    (loss*factor).backward(retain_graph=j+micro<len(anchors))
                    loss_value+=float(loss.detach()*factor)
                exposure[i]['first_slot'][anchors]+=1
                _,vm,ix=action_windows(tr.data,anchors,12)
                future=vm&(ix!=anchors[:,None]);exposure[i]['future_slot'].scatter_add_(0,ix[future],torch.ones_like(ix[future]))
                exposure[i]['optimizer_updates'][ix[vm].unique()]+=1
        grads=[p.grad for p in model.parameters() if p.grad is not None]
        grad_norm=float(torch.sqrt(sum(g.detach().float().square().sum() for g in grads)))
        if not math.isfinite(loss_value) or not math.isfinite(grad_norm) or grad_norm==0:raise RuntimeError('Nonfinite/zero training gradient')
        if c['method']=='visual_history_b':torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step();scheduler.step();ema.step(model);updates+=1;position+=len(selected)
        last_report.update(loss=loss_value,grad_norm=grad_norm,updates=updates,
            peak_cuda_bytes=torch.cuda.max_memory_allocated() if device.startswith('cuda') else 0)
        print(json.dumps(last_report),flush=True)
        if position==len(deck):epoch+=1;deck=None;position=0
        if deck is None or (max_updates is not None and updates-started_updates>=max_updates):snapshot()
        if max_updates is not None and updates-started_updates>=max_updates:break
    return last_report


def load_frontend(c,checkpoint=None,device='cuda'):
    file=path(checkpoint or path(c['output'])/'frontend.pt')
    saved=torch.load(file,map_location='cpu',weights_only=False)
    if saved['identity']!=identity(c,'frontend'):raise ValueError('Frontend/checkpoint identity mismatch')
    model=make_model(c);model.load_state_dict(saved['ema'],strict=True)
    return model.to(device).eval(),sha256(file)


@torch.no_grad()
def nominal(c,tr,model,model_sha,device='cuda',limit=None):
    from .visual_history_b.features import load_or_build
    features=move(load_or_build(tr,path(c['output'])/'features',device,limit=limit),device)
    d=move(tr.data,device);n=len(features['time'])
    key=dict(version=c['model_version'],frontend_sha256=model_sha,source_sha256=tr.entry['source_sha256'],
             horizon=12,commit=3,ddim=16,ticks=n,statistics_sha256=sha256(c['statistics']))
    filename=path(c['output'])/'nominal'/(hashlib.sha256(json.dumps(key,sort_keys=True).encode()).hexdigest()+'.pt')
    if filename.exists():
        saved=torch.load(filename,map_location=device,weights_only=False)
        if saved['identity']!=key:raise ValueError('Nominal identity mismatch')
        return saved['plans'],saved['cursors'],saved['visual']
    conditions,visual,_=model.encode(d,features,stop=n);plans=[];cursors=[]
    generator=torch.Generator(device=device).manual_seed(c['seed'])
    for t in range(n):
        if t%3==0:plan=model.predict(conditions[t:t+1],torch.randn(1,12,29,device=device,generator=generator))[0]
        plans.append(plan);cursors.append(t%3)
    result=(torch.stack(plans),torch.tensor(cursors,device=device),visual)
    save(filename,dict(identity=key,plans=result[0].cpu(),cursors=result[1].cpu(),visual=result[2].cpu()))
    return result


def train_backend(c,*,resume=None,max_updates=None,device='cuda'):
    if c['method']!='visual_history_b':raise ValueError('FP has no appended feedback branch')
    from .visual_history_b.feedback import new_feedback,inputs
    if not resume and (path(c['output'])/'backend.pt').exists():raise FileExistsError('Existing backend requires explicit --resume')
    torch.manual_seed(c['backend_seed']);pool=Pool(c['manifest']);front,front_sha=load_frontend(c,device=device)
    model=new_feedback(statistics(c)).to(device).train();opt=torch.optim.AdamW(model.parameters(),lr=c['backend_lr'],weight_decay=1e-4)
    fingerprint=dict(identity(c,'backend'),frontend_sha256=front_sha)
    epoch=position=updates=0;deck=None;ids=pool.ids('train')[:c.get('smoke_trajectories',len(pool.ids('train')))]
    if resume:
        s=torch.load(path(resume),map_location=device,weights_only=False)
        if s['identity']!=fingerprint:raise ValueError('Backend resume mismatch')
        model.load_state_dict(s['model'],strict=True);opt.load_state_dict(s['optimizer']);restore_rng(move(s['rng'],'cpu'))
        epoch,position,updates,deck=s['epoch'],s['position'],s['updates'],s['deck']
    start_updates=updates
    while epoch<c['backend_epochs']:
        if deck is None:deck=torch.randperm(len(ids)).tolist();position=0
        tr=pool.trajectory(ids[deck[position]]);d=move(tr.data,device)
        plans,cursors,visual=nominal(c,tr,front,front_sha,device,c.get('backend_smoke_ticks',c.get('smoke_ticks')))
        stop=len(plans);inp=inputs(d,visual,plans,cursors,0,stop)
        opt.zero_grad(set_to_none=True);raw,_=model(inp)
        base=plans[torch.arange(stop,device=device),cursors][None]
        chain=model.compose_chain(base,raw,None,d['limits'],previous=d['previous_target'][:stop][None])
        valid=d['supervision_mask'][:stop][None]
        loss=model.objective(chain['u_exec'],d['u'][:stop][None],chain['delta'],valid,
                             u_pre=chain['u_pre'],execution_bounds=chain['execution_bounds'])
        loss.backward()
        groups={name:float(torch.sqrt(sum((p.grad.detach().float().square().sum() for p in module.parameters() if p.grad is not None),torch.tensor(0.,device=device))))
                for name,module in [('visual',model.visual),('tactile',model.tactile),('motion',model.motion),('feedback',model.feedback),('memory',model.memory),('transformer',model.transformer),('policy',model.policy)]}
        if not torch.isfinite(loss) or not all(math.isfinite(v) for v in groups.values()):raise RuntimeError('Invalid feedback gradient')
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();updates+=1;position+=1
        report=dict(updates=updates,loss=float(loss.detach()),gradient_norms=groups,supervised_ticks=int(valid.sum()),
                    scope='complete feedback trunk; no near-hole gate',peak_cuda_bytes=torch.cuda.max_memory_allocated() if device.startswith('cuda') else 0,
                    contact_ticks=int((d['force'][:stop].reshape(stop,5,3).norm(dim=-1)>.1).any(-1).sum()))
        print(json.dumps(report),flush=True)
        if position==len(deck):epoch+=1;position=0;deck=None
        save(path(c['output'])/'backend.pt',dict(identity=fingerprint,model=model.state_dict(),optimizer=opt.state_dict(),
             rng=rng_state(),epoch=epoch,position=position,updates=updates,deck=deck,report=report))
        if max_updates is not None and updates-start_updates>=max_updates:break
    return report


@torch.no_grad()
def evaluate(c,*,checkpoint=None,device='cuda',limit=None):
    pool=Pool(c['manifest']);model,_=load_frontend(c,checkpoint,device)
    metrics=dict(full_h_error2=0.,full_h_channels=0,execution_error2=0.,execution_channels=0)
    for i in pool.ids('validation')[:1 if c.get('smoke_ticks') else None]:
        tr=pool.trajectory(i);d=tr.data;n=min(len(tr),limit or c.get('smoke_ticks',len(tr)))
        generator=torch.Generator(device=device).manual_seed(c['seed'])
        if c['method']=='visual_history_b':
            from .visual_history_b.features import load_or_build
            features=move(load_or_build(tr,path(c['output'])/'features',device,limit=n),device)
            cond,_,_=model.encode(move(d,device),features,stop=n)
            for t in range(0,n,3):
                pred=model.predict(cond[t:t+1],torch.randn(1,12,29,device=device,generator=generator)).cpu()
                truth,valid,_=action_windows(d,[t],12)
                for name,m in [('full_h',valid),('execution',valid&(torch.arange(12)[None]<min(3,n-t)))]:
                    metrics[name+'_error2']+=float(((pred-truth).square()*m[...,None]).sum());metrics[name+'_channels']+=int(m.sum())*29
        else:
            from .implicitrdp_fp.data import sample,collate
            for r in range(0,n,6):
                noise=torch.randn(1,16,44,device=device,generator=generator);slow=None
                for j in range(min(6,n-r)):
                    b=collate([sample(tr,r,known_until=r+j)],device)
                    if slow is None:slow=model.slow(model.normalize_inputs(b))
                    pred=model.predict(b,noise,slow).cpu()[0,:,:29]+d['q'][r]
                    truth,valid,index=action_windows(d,[r],16,offset=-1)
                    # Full remaining horizon uses ONLY forces available now; slot0 is never a real-time score.
                    m=valid[0]&(index[0]>=r+j);err=(pred-truth[0]).square()
                    metrics['full_h_error2']+=float((err*m[:,None]).sum());metrics['full_h_channels']+=int(m.sum())*29
                    metrics['execution_error2']+=float(err[1+j].sum());metrics['execution_channels']+=29
    return {**metrics,**{name+'_mse_rad2':metrics[name+'_error2']/max(1,metrics[name+'_channels']) for name in ('full_h','execution')},
            'scope':'offline development validation; no success-rate claim'}


@torch.no_grad()
def evaluate_backend(c,*,checkpoint=None,device='cuda',limit=None):
    if c['method']!='visual_history_b':raise ValueError('FP has no separate backend')
    from .visual_history_b.feedback import new_feedback,inputs
    pool=Pool(c['manifest']);front,front_sha=load_frontend(c,device=device)
    saved=torch.load(path(checkpoint or path(c['output'])/'backend.pt'),map_location='cpu',weights_only=False)
    if saved['identity']!=dict(identity(c,'backend'),frontend_sha256=front_sha):raise ValueError('Backend evaluation identity mismatch')
    rear=new_feedback(statistics(c)).to(device).eval();rear.load_state_dict(saved['model'],strict=True)
    squared=0.;channels=0;normalized=0.;contact_squared=0.;contact_channels=0
    for i in pool.ids('validation')[:1 if c.get('smoke_ticks') else None]:
        tr=pool.trajectory(i);d=move(tr.data,device)
        plans,cursors,visual=nominal(c,tr,front,front_sha,device,limit or c.get('backend_smoke_ticks'))
        n=len(plans);raw,_=rear(inputs(d,visual,plans,cursors,0,n))
        base=plans[torch.arange(n,device=device),cursors][None]
        chain=rear.compose_chain(base,raw,None,d['limits'],previous=d['previous_target'][:n][None])
        mask=d['supervision_mask'][:n];error=(chain['u_exec'][0]-d['u'][:n]).square()
        squared+=float(error[mask].sum());channels+=int(mask.sum())*29
        norm=error*rear.action_scale.square();normalized+=float((.5*norm[:,:7].mean(-1)+.5*norm[:,7:].mean(-1))[mask].sum())
        contact=mask&(d['force'][:n].reshape(n,5,3).norm(dim=-1)>.1).any(-1)
        contact_squared+=float(error[contact].sum());contact_channels+=int(contact.sum())*29
    return dict(executed_mse_rad2=squared/max(channels,1),valid_ticks=channels//29,
                equal_arm_hand_normalized_mse=normalized/max(channels//29,1),contact_ticks=contact_channels//29,
                contact_mse_rad2=contact_squared/max(contact_channels,1),scope='held-out teacher-forced source replay; not autonomous success')


@torch.no_grad()
def prepare_backend(c,device='cuda'):
    if c['method']!='visual_history_b':raise ValueError('FP has no separate backend')
    pool=Pool(c['manifest']);front,digest=load_frontend(c,device=device);count=0
    for split in ('train','validation'):
        for i in pool.ids(split)[:c.get('smoke_trajectories')]:
            nominal(c,pool.trajectory(i),front,digest,device,c.get('backend_smoke_ticks'));count+=1
    return dict(histories=count,frontend_sha256=digest,horizon=12,commit=3,cache='new matched frontend; rebuilt if missing')
