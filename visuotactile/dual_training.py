"""Finite, resumable trainers for the two separate Tight-Insertion methods."""
import copy,hashlib,json,math,random,time,os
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
    return value.to(device,non_blocking=True) if isinstance(value,torch.Tensor) else value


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


def pace(c,work_seconds):
    """Resource pacing changes wall clock only, never samples or optimizer math."""
    setting=path(c['output'])/'resource_target.json'
    ratio=float(json.loads(setting.read_text()).get('idle_ratio',0.)) if setting.exists() else 0.
    delay=max(0.,min(2.,ratio))*work_seconds
    if delay:time.sleep(min(delay,30.))
    return delay


def train(c,*,resume=None,max_updates=None,stage='frontend',device='cuda'):
    if c.get('deterministic',False):
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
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
    batch=c['effective_batch'];steps_per_epoch=math.ceil(len(base)/batch);total_steps=c['epochs']*steps_per_epoch
    source_actions=sum(int(pool.records[i]['supervision_mask'].sum()) for i in ids)
    def learning_rate_factor(step):
        if c['method']!='implicitrdp_fp':return 1.
        warm=min((step+1)/c['warmup_updates'],1.)
        progress=min(max(step-c['warmup_updates'],0)/max(total_steps-c['warmup_updates'],1),1.)
        return warm*.5*(1+math.cos(math.pi*progress))
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,learning_rate_factor)
    exposure={i:{k:torch.zeros(len(pool.records[i]['time']),dtype=torch.long) for k in ('first_slot','future_slot','optimizer_updates')} for i in ids}
    for i in ids:
        exposure[i]['action_coefficient']=torch.zeros(len(pool.records[i]['time']),dtype=torch.float64)
        exposure[i]['force_coefficient']=torch.zeros(len(pool.records[i]['time']),15,dtype=torch.float64)
    if resume:
        saved=torch.load(path(resume),map_location='cpu',weights_only=False)
        if saved['identity']!=fingerprint:raise ValueError('Resume configuration/data/model identity mismatch')
        model.load_state_dict(saved['model'],strict=True);averaged.load_state_dict(saved['ema'],strict=True)
        opt.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler']);restore_rng(move(saved['rng'],'cpu'))
        epoch=saved['epoch'];position=saved['position'];updates=saved['updates'];deck=saved['deck']
        exposure=move(saved['exposure'],'cpu');ema.optimization_step=updates
    path(c['output']).mkdir(parents=True,exist_ok=True)
    cache=OrderedDict();started_updates=updates;last_report={}
    def trajectory(i):
        if i not in cache:
            cache[i]=pool.trajectory(i)
            if len(cache)>131:cache.popitem(last=False)
        return cache[i]
    def snapshot():
        save(path(c['output'])/'frontend.pt',dict(identity=fingerprint,model=model.state_dict(),ema=averaged.state_dict(),
            optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),rng=rng_state(),epoch=epoch,position=position,
            deck=deck,updates=updates,exposure=exposure,report=last_report))
    prefetched=None;iterator=None
    if c['method']=='implicitrdp_fp' and c.get('prefetch_workers',0):
        from .dual_prefetch import loader
        prefetched,sampler=loader(c['manifest'],base,batch,c['prefetch_workers'])
    while epoch<c['epochs']:
        if deck is None:deck=torch.randperm(len(base)).tolist();position=0;iterator=None
        if prefetched is not None and iterator is None:
            sampler.indices=deck[position:];iterator=iter(prefetched)
        selected=[base[x] for x in deck[position:position+batch]]
        step_started=time.perf_counter();opt.zero_grad(set_to_none=True);loss_value=0.;micro=c['microbatch']
        if c['method']=='implicitrdp_fp':
            from .implicitrdp_fp.data import sample,collate
            io_started=time.perf_counter()
            cpu_batch=next(iterator) if iterator is not None else collate([sample(trajectory(i),t) for i,t in selected],'cpu')
            io_seconds=time.perf_counter()-io_started
            channel_mass=int(cpu_batch['target_valid'].sum())
            action_sum=force_sum=action_mass=force_mass=0.
            for start in range(0,len(selected),micro):
                value=move({k:v[start:start+micro] for k,v in cpu_batch.items()},device)
                loss,parts=model.loss(value);factor=float(value['target_valid'].sum())/channel_mass
                (loss*factor).backward();loss_value+=float(loss.detach())*factor
                am=int(value['target_valid'][...,:29].sum());fm=int(value['target_valid'][...,29:].sum())
                action_sum+=float(parts['action'])*am;force_sum+=float(parts['force'])*fm;action_mass+=am;force_mass+=fm
            last_report=dict(action=action_sum/max(action_mass,1),force=force_sum/max(force_mass,1),valid_channels=channel_mass,input_wait_seconds=io_seconds)
            touched={}
            for batch_index,(i,t) in enumerate(selected):
                exposure[i]['first_slot'][t]+=1
                _,valid,index=action_windows(trajectory(i).data,[t],16,offset=-1)
                source=index[valid];future=source[source!=t]
                exposure[i]['action_coefficient'].scatter_add_(0,source,torch.full((len(source),),1/channel_mass,dtype=torch.float64))
                fm=cpu_batch['target_valid'][batch_index,:,29:]
                for slot in range(16):
                    if fm[slot].any():exposure[i]['force_coefficient'][int(index[0,slot])]+=fm[slot].double()/channel_mass
                exposure[i]['future_slot'].scatter_add_(0,future,torch.ones_like(future))
                touched.setdefault(i,set()).update(source.tolist())
            for i,ticks in touched.items():exposure[i]['optimizer_updates'][list(ticks)]+=1
        else:
            from .visual_history_b.features import load_or_build
            for i in selected:
                tr=trajectory(i);d=move(tr.data,device)
                limit=c.get('smoke_ticks');features=move(load_or_build(tr,path(c.get('feature_directory',str(path(c['output'])/'features'))),device,limit=limit),device)
                stop=len(features['time']);conditions,_,_=model.encode(d,features,stop=stop,backend=False)
                # Accumulate dL/dcondition across U-Net microbatches; traverse the
                # recurrent observation graph ONCE, exactly the chain rule.
                leaves=conditions.detach().requires_grad_(True)
                anchors,weights,counts=overlap_weights(tr.data,12)
                keep=anchors<stop;anchors=anchors[keep];weights=weights[keep]
                # Each original source action has total weight one per full visit.
                denominator=source_actions/steps_per_epoch
                for j in range(0,len(anchors),micro):
                    a=anchors[j:j+micro];truth,valid,_=action_windows(tr.data,a,12)
                    w=weights[j:j+micro].to(device);mass=(w*valid.to(device)).sum()
                    loss=model.loss(leaves[a.to(device)],truth.to(device),valid.to(device),weight=w)
                    factor=mass/denominator
                    (loss*factor).backward()
                    loss_value+=float(loss.detach()*factor)
                if leaves.grad is not None:conditions.backward(leaves.grad)
                exposure[i]['first_slot'][anchors]+=1
                _,vm,ix=action_windows(tr.data,anchors,12)
                exposure[i]['action_coefficient'].scatter_add_(0,ix[vm],weights[vm].double()/denominator)
                future=vm&(ix!=anchors[:,None]);exposure[i]['future_slot'].scatter_add_(0,ix[future],torch.ones_like(ix[future]))
                exposure[i]['optimizer_updates'][ix[vm].unique()]+=1
        grads=[p.grad for p in model.parameters() if p.grad is not None]
        grad_norm=float(torch.sqrt(sum(g.detach().float().square().sum() for g in grads)))
        if not math.isfinite(loss_value) or not math.isfinite(grad_norm) or grad_norm==0:raise RuntimeError('Nonfinite/zero training gradient')
        if c['method']=='visual_history_b':torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step();scheduler.step();ema.step(model);updates+=1;position+=len(selected)
        last_report.update(loss=loss_value,grad_norm=grad_norm,updates=updates,epoch=epoch,position=position,step_seconds=time.perf_counter()-step_started,
            source_objective='epoch_mean_global_source_action' if c['method']=='visual_history_b' else 'author_valid_channel_mean',
            peak_cuda_bytes=torch.cuda.max_memory_allocated() if device.startswith('cuda') else 0)
        last_report['pacing_seconds']=pace(c,last_report['step_seconds'])
        last_report.update(total_updates=total_steps,remaining_updates=total_steps-updates,utc=time.time())
        atomic_json(path(c['output'])/'progress.json',last_report)
        with (path(c['output'])/'curve.jsonl').open('a') as f:f.write(json.dumps(last_report)+'\n')
        print(json.dumps(last_report),flush=True)
        if position==len(deck):epoch+=1;deck=None;position=0
        if deck is None or updates%c.get('checkpoint_updates',300)==0 or (max_updates is not None and updates-started_updates>=max_updates):snapshot()
        if deck is None and epoch in c.get('milestones',[]):
            save(path(c['output'])/f'frontend_epoch_{epoch:04d}.pt',dict(identity=fingerprint,ema=averaged.state_dict(),epoch=epoch,updates=updates))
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
    features=move(load_or_build(tr,path(c.get('feature_directory',str(path(c['output'])/'features'))),device,limit=limit),device)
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
    # Keep serial DDIM: the batched candidate exceeded the command parity gate.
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
        s=torch.load(path(resume),map_location='cpu',weights_only=False)
        if s['identity']!=fingerprint:raise ValueError('Backend resume mismatch')
        model.load_state_dict(s['model'],strict=True);opt.load_state_dict(s['optimizer']);restore_rng(move(s['rng'],'cpu'))
        epoch,position,updates,deck=s['epoch'],s['position'],s['updates'],s['deck']
    start_updates=updates;path(c['output']).mkdir(parents=True,exist_ok=True)
    while epoch<c['backend_epochs']:
        step_started=time.perf_counter()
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
        report.update(epoch=epoch,position=position,total_updates=c['backend_epochs']*len(ids),remaining_updates=c['backend_epochs']*len(ids)-updates,step_seconds=time.perf_counter()-step_started,utc=time.time())
        report['pacing_seconds']=pace(c,report['step_seconds'])
        atomic_json(path(c['output'])/'backend_progress.json',report)
        with (path(c['output'])/'backend_curve.jsonl').open('a') as f:f.write(json.dumps(report)+'\n')
        print(json.dumps(report),flush=True)
        if position==len(deck):epoch+=1;position=0;deck=None
        if deck is None or updates%c.get('checkpoint_updates',50)==0 or (max_updates is not None and updates-start_updates>=max_updates):
            save(path(c['output'])/'backend.pt',dict(identity=fingerprint,model=model.state_dict(),optimizer=opt.state_dict(),
                 rng=rng_state(),epoch=epoch,position=position,updates=updates,deck=deck,report=report))
        if deck is None and epoch in c.get('backend_milestones',[]):
            save(path(c['output'])/f'backend_epoch_{epoch:04d}.pt',dict(identity=fingerprint,model=model.state_dict(),epoch=epoch,updates=updates))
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
            features=move(load_or_build(tr,path(c.get('feature_directory',str(path(c['output'])/'features'))),device,limit=n),device)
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
