"""Finite, resumable ACT training with complete legal-anchor traversals."""
import concurrent.futures
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from .vitac_data import PoolDataset, cache_images, causal_window, image_tensor, load_corpus, fit_statistics, read_json, targets
from .vitac_model import make_model, forward, losses
from .training_resources import atomic_json


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False


def corpus(root):
    return torch.load(root/'records.pt',map_location='cpu',weights_only=False),read_json(root/'normalization.json')


def prepare(root,config):
    import cv2
    cv2.setNumThreads(1)
    root.mkdir(parents=True,exist_ok=True)
    records,audit=load_corpus(config['pool'])
    atomic_json(root/'data_contract.json',audit);torch.save(records,root/'records.pt')
    atomic_json(root/'normalization.json',fit_statistics(records))
    cache=root/'rgb180x320'
    # Distinct trajectory files, bounded workers; never copy a simulator project.
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as workers:
        completed=0
        for _ in workers.map(lambda item:cache_images(dict([item]),cache),records.items()):
            completed+=1
            atomic_json(root/'prepare_status.json',dict(trajectories=completed,total=len(records),utc=time.time()))
    atomic_json(root/'prepare_complete.json',dict(trajectories=len(records),normalization_sha256=sha(root/'normalization.json'),utc=time.time()))


def dataset(root,split):
    records,stats=corpus(root)
    return PoolDataset(records,stats,root/'rgb180x320',split)


def batch_to(batch,*,augment=False):
    return {k:(image_tensor(v.cuda(non_blocking=True),augment=augment) if k=='image' else v.cuda(non_blocking=True)) for k,v in batch.items()}


def optimizer(model):
    visual=[p for n,p in model.named_parameters() if p.requires_grad and 'backbones' in n]
    other=[p for n,p in model.named_parameters() if p.requires_grad and 'backbones' not in n]
    return torch.optim.AdamW([dict(params=other,lr=1e-4,initial_lr=1e-4),
                              dict(params=visual,lr=1e-5,initial_lr=1e-5)],weight_decay=1e-4)


def learning_rate_factor(step,total,warmup=1000):
    """Exact public transformers cosine-with-warmup multiplier (no LR floor)."""
    if step<warmup:return float(step)/max(1,warmup)
    progress=float(step-warmup)/max(1,total-warmup)
    return max(0.,.5*(1.+math.cos(math.pi*progress)))


def acceptance(root,config):
    seed_all(0);records,stats=corpus(root);chosen=[]
    full=next((k,r) for k,r in records.items() if r['entry']['split']=='train' and 'takeover_tick' not in r['entry'])
    correction=next((k,r) for k,r in records.items() if 'takeover_tick' in r['entry'])
    for (identity,r),a in [(full,int(np.flatnonzero(full[1]['legal'])[40])),(correction,int(np.flatnonzero(correction[1]['legal'])[0])),(full,len(full[1]['time'])-3)]:
        actual=causal_window(r['time'],r['q'],r['force_time'],r['force'],r['force_valid'],r['time'][a])
        prefix=causal_window(r['time'][:a+1],r['q'][:a+1],r['force_time'][:2*(a+1)],r['force'][:2*(a+1)],r['force_valid'][:2*(a+1)],r['time'][a])
        assert np.array_equal(actual['qpos'],prefix['qpos']) and np.array_equal(actual['tactile'],prefix['tactile'])
        label=targets(r,a);assert np.max(np.abs((label['actions'][0]+r['q'][a])-r['u'][a]))<1e-6
        chosen.append(dict(identity=identity,anchor=a,time_s=float(r['time'][a]),q_t=r['q'][a].tolist(),
                           proprio_grid=actual['proprio_grid'].tolist(),tactile_grid=actual['tactile_grid'].tolist(),
                           raw_force_N=actual['tactile'][:,:15].tolist(),relative_force_N=actual['tactile'][:,15:].tolist(),
                           relative_command=label['actions'][0].tolist(),restored_absolute_command=(label['actions'][0]+r['q'][a]).tolist(),
                           expert_command=r['u'][a].tolist(),valid_action_slots=int(label['action_valid'].sum()),valid_future_force_slots=int(label['future_valid'].sum()),
                           input_prefix_parity=True))
    sample_records={k:records[k] for k in {full[0],correction[0]}}
    cache_images(sample_records,root/'rgb180x320')
    ds=PoolDataset(sample_records,stats,root/'rgb180x320','train')
    indices=np.linspace(0,len(ds)-1,8,dtype=int).tolist();batch=batch_to(next(iter(DataLoader(Subset(ds,indices),batch_size=8))))
    model=make_model().cuda();opt=optimizer(model);start=time.time();values=[];gradient={}
    model.eval()
    with torch.no_grad():
        before=losses(forward(model,batch,posterior=False),batch)
        prediction=forward(model,batch,posterior=False)[0]
        changed=dict(batch,future_tactile=batch['future_tactile']+137.,actions=batch['actions']-77.)
        alternate=forward(model,changed,posterior=False)[0]
        assert torch.equal(prediction,alternate),'Future labels changed a causal deployment prediction'
    for step in range(32):
        model.train();opt.zero_grad(set_to_none=True);value=losses(forward(model,batch,teacher=step<24),batch);value['loss'].backward()
        if step==0:
            for tag,token in [('vision','backbones'),('future_force','tactile_head'),('action','action_head')]:
                gradient[tag]=sum(float(p.grad.detach().float().norm()) for n,p in model.named_parameters() if token in n and p.grad is not None)
            assert all(math.isfinite(v) and v>0 for v in gradient.values())
        opt.step();values.append({k:float(v.detach()) for k,v in value.items()})
    model.eval()
    with torch.no_grad():after=losses(forward(model,batch,posterior=False),batch)
    assert np.mean([v['loss'] for v in values[-4:]])<np.mean([v['loss'] for v in values[:4]]),'Small real-sample fitting did not improve'
    atomic_json(root/'adaptation_acceptance.json',dict(samples=chosen,gradient_norms=gradient,debug_steps=32,
        debug_weights_discarded=True,formal_updates=0,future_label_invariance=True,without_action_posterior=True,
        debug_history=values,prior_before={k:float(v) for k,v in before.items()},prior_after={k:float(v) for k,v in after.items()},wall_s=time.time()-start))


def profile(root,config):
    seed_all(0);ds=dataset(root,'train');available=[i for i,(identity,a) in enumerate(ds.anchors) if (root/'rgb180x320'/(identity+'.npy')).exists()]
    model=make_model().cuda();opt=optimizer(model);rows=[];best=0
    for micro in [8,16,32]:
        subset=Subset(ds,[available[i%len(available)] for i in range(micro)])
        batch=batch_to(next(iter(DataLoader(subset,batch_size=micro))))
        try:
            for teacher in [True,False]:
                torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
                for step in range(3):
                    model.train();opt.zero_grad(set_to_none=True);v=losses(forward(model,batch,teacher=teacher),batch);v['loss'].backward();opt.step()
                torch.cuda.synchronize();elapsed=(time.perf_counter()-start)/3
                free,total=torch.cuda.mem_get_info();peak=torch.cuda.max_memory_allocated()
                rows.append(dict(microbatch=micro,teacher=teacher,seconds_per_micro_update=elapsed,peak_allocated=peak,free_after=free))
            if min(r['free_after'] for r in rows[-2:])>=4*2**30:best=micro
        except torch.cuda.OutOfMemoryError:
            opt.zero_grad(set_to_none=True);torch.cuda.empty_cache();rows.append(dict(microbatch=micro,oom=True));break
    if not best:raise RuntimeError('Measured microbatch does not preserve 4GiB free VRAM')
    iterations=math.ceil(len(ds)/128)
    relevant=[r for r in rows if r['microbatch']==best and 'seconds_per_micro_update' in r]
    compute_hours=sum(r['seconds_per_micro_update']*(45 if r['teacher'] else 15)*iterations*math.ceil(128/best) for r in relevant)/3600
    cfg=dict(config,microbatch=best,effective_batch=128,epochs=60,teacher_epochs=45,seed=0,anchors_per_epoch=len(ds),steps_per_epoch=iterations,expected_updates=60*iterations,checkpoint_selection='fixed_epoch60',measured_compute_hours=compute_hours,
             scheduler='public cosine with 1000-step linear warmup; no floor',lr=1e-4,lr_backbone=1e-5,weight_decay=1e-4,
             initialization='torchvision ResNet18 IMAGENET1K_V1; all other parameters fresh seed0',precision='float32; no autocast; no matmul TF32')
    atomic_json(root/'throughput_profile.json',dict(rows=rows,estimated_compute_hours=compute_hours,scope='Actual real-sample forward/backward/AdamW; excludes streaming I/O, validation, checkpoints and resource waits'))
    atomic_json(root/'locked_config.json',cfg)


def atomic_torch(path,value):
    tmp=path.with_suffix('.tmp');torch.save(value,tmp);tmp.replace(path)


def validate(model,ds,micro):
    model.eval();totals={};samples=0
    with torch.no_grad():
        for raw in DataLoader(ds,batch_size=micro,num_workers=2,pin_memory=True):
            batch=batch_to(raw);n=len(batch['qpos']);value=losses(forward(model,batch,posterior=False),batch)
            for k,v in value.items():totals[k]=totals.get(k,0.)+float(v)*n
            samples+=n
    return {k:v/samples for k,v in totals.items()}|dict(anchors=samples,mode='prior_z0_predicted_future_tactile')


def train(root,config,session_root,*,resume=False):
    from .state_resources import lease_for
    locked=read_json(root/'locked_config.json');assert locked['epochs']==60 and locked['teacher_epochs']==45 and locked['seed']==0
    session=read_json(session_root/'session.json');lease=lease_for(session_root,deadline=session['deadline'])
    seed_all(0);train_ds=dataset(root,'train');val_ds=dataset(root,'validation');model=make_model().cuda();opt=optimizer(model)
    output=root/'training';output.mkdir(exist_ok=True);updates=0;epoch=1;cursor=0;history=[];coverage=np.zeros(len(train_ds),np.int16)
    epoch_sums={};epoch_seen=0
    if resume:
        saved=torch.load(output/'resume.pt',map_location='cpu',weights_only=False)
        assert saved['config']==locked and saved['normalization_sha256']==sha(root/'normalization.json')
        model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer'])
        updates=saved['updates'];epoch=saved['epoch'];cursor=saved['cursor'];history=saved['history'];coverage=saved['coverage']
        epoch_sums=saved['epoch_sums'];epoch_seen=saved['epoch_seen']
        torch.set_rng_state(saved['torch_rng']);torch.cuda.set_rng_state_all(saved['cuda_rng']);np.random.set_state(saved['numpy_rng']);random.setstate(saved['python_rng'])
        # Preserve attempted tail receipts but exclude work absent from durable state.
        receipts=output/'updates.jsonl'
        if receipts.exists():
            rows=[json.loads(line) for line in receipts.read_text().splitlines()]
            durable=[r for r in rows if r['update']<=updates];tail=[r for r in rows if r['update']>updates]
            if tail:atomic_json(output/f'discarded_tail_{time.time_ns()}.json',dict(durable_updates=updates,discarded=tail))
            receipts.write_text(''.join(json.dumps(r)+'\n' for r in durable))
    elif (output/'resume.pt').exists():raise ValueError('Existing training requires explicit full-state --resume')
    def checkpoint(current_epoch,next_cursor):
        atomic_torch(output/'resume.pt',dict(model=model.state_dict(),optimizer=opt.state_dict(),updates=updates,
            epoch=current_epoch,cursor=next_cursor,history=history,coverage=coverage,config=locked,
            normalization_sha256=sha(root/'normalization.json'),epoch_sums=epoch_sums,epoch_seen=epoch_seen,
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),numpy_rng=np.random.get_state(),python_rng=random.getstate()))
    start=time.time();micro=locked['microbatch'];total_updates=locked['expected_updates']
    if not resume:
        atomic_json(output/'initialization.json',dict(seed=0,pretrained_source='https://download.pytorch.org/models/resnet18-f37072fd.pth',
            pretrained_sha256=sha(Path(torch.hub.get_dir())/'checkpoints/resnet18-f37072fd.pth'),
            author_task_weights=False,author_demonstrations=False,normalization_sha256=sha(root/'normalization.json'),
            locked_config_sha256=sha(root/'locked_config.json'),utc=time.time()))
        checkpoint(1,0)
    for ep in range(epoch,61):
        model.train();teacher=ep<=45;order=torch.randperm(len(train_ds),generator=torch.Generator().manual_seed(ep)).tolist();start_batch=cursor if ep==epoch else 0
        remaining=order[start_batch*128:];loader=DataLoader(Subset(train_ds,remaining),batch_size=128,num_workers=4,pin_memory=True,prefetch_factor=2,generator=torch.Generator().manual_seed(4001+ep))
        if ep!=epoch:epoch_sums={};epoch_seen=0
        sums=epoch_sums;seen=epoch_seen;epoch_start=time.time()
        for bi,raw in enumerate(loader,start_batch):
            with lease.block():
                actual=len(raw['qpos']);opt.zero_grad(set_to_none=True)
                factor=learning_rate_factor(updates,total_updates)
                for group in opt.param_groups:group['lr']=group['initial_lr']*factor
                metric={}
                for lo in range(0,actual,micro):
                    batch=batch_to({k:v[lo:lo+micro] for k,v in raw.items()},augment=True)
                    value=losses(forward(model,batch,teacher=teacher),batch);weight=len(batch['qpos'])/actual
                    if not torch.isfinite(value['loss']):raise FloatingPointError('Non-finite real-batch loss; optimizer not committed')
                    (value['loss']*weight).backward()
                    for k,v in value.items():metric[k]=metric.get(k,0.)+float(v.detach())*weight
                if not torch.stack([torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]).all():raise FloatingPointError('Non-finite gradient; optimizer not committed')
                opt.step();updates+=1;coverage[np.asarray(order[bi*128:bi*128+actual])]+=1;seen+=actual
                for k,v in metric.items():sums[k]=sums.get(k,0.)+v*actual
                epoch_sums=sums;epoch_seen=seen
                with (output/'updates.jsonl').open('a') as f:f.write(json.dumps(dict(epoch=ep,update=updates,batch=bi,anchors=actual,teacher=teacher,lr=opt.param_groups[0]['lr'],metrics=metric,utc=time.time()))+'\n')
                atomic_json(output/'status.json',dict(epoch=ep,next_batch=bi+1,successful_updates=updates,anchors_this_attempt_epoch=seen,teacher=teacher,wall_s=time.time()-start,utc=time.time()))
                if updates%100==0:checkpoint(ep,bi+1)
        validation=validate(model,val_ds,micro)
        history.append(dict(epoch=ep,updates=updates,teacher=teacher,training={k:v/seen for k,v in sums.items()},validation=validation,epoch_wall_s=time.time()-epoch_start))
        atomic_json(output/'curves.json',history);epoch_sums={};epoch_seen=0;checkpoint(ep+1,0);cursor=0
        if ep in [45,60]:
            atomic_torch(output/f'epoch{ep:02d}.pt',dict(model=model.state_dict(),config=locked,statistics=read_json(root/'normalization.json'),epoch=ep,updates=updates,coverage_min=int(coverage.min()),coverage_max=int(coverage.max()),upstream_commit=locked['upstream_commit']))
    assert updates==locked['expected_updates'] and int(coverage.min())==60 and int(coverage.max())==60
    atomic_json(output/'complete.json',dict(epoch=60,successful_updates=updates,anchors_per_epoch=len(train_ds),training_anchors=len(train_ds)*60,coverage_min=int(coverage.min()),coverage_max=int(coverage.max()),teacher_epochs=45,prediction_epochs=15,final_sha256=sha(output/'epoch60.pt'),wall_s=time.time()-start,normalization_sha256=sha(root/'normalization.json'),selection='fixed_epoch60'))
