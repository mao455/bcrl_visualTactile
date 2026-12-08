"""Two real-contact updates, strict optimizer/EMA reload; isolated from formal weights."""
import argparse,copy,json,time,torch
from visuotactile.dual_data import Pool,path,atomic_json,sha256
from visuotactile.dual_training import load_config,load_frontend,make_model,move,identity,save,rng_state,restore_rng
from visuotactile.dual_methods import GEOMETRY_METHODS,STATE_METHODS
from visuotactile.visual_history_b.features import load_or_build
from visuotactile.visual_history_a.objective import ReachedObjective,slice_context
from visuotactile.dual_temporal import overlap_weights,action_windows
from visuotactile.models.vendor.ema_model import EMAModel

def run(cfile):
    c=load_config(cfile);method=c['method'];torch.manual_seed(c['seed']);torch.set_num_threads(2)
    base=load_config('configs/'+method+'.json');pool=Pool(c['manifest']);tr=pool.trajectory(pool.ids('train')[0]);d=move(tr.data,'cuda')
    model=(make_model(base).to('cuda') if method=='visual_history_a2' else load_frontend(base,device='cuda')[0]).train()
    opt=model.optimizer();averaged=copy.deepcopy(model).eval().requires_grad_(False);ema=EMAModel(averaged,power=.75)
    features=move(load_or_build(tr,path(c['feature_directory']),'cuda'),'cuda')
    a,w,_=overlap_weights(tr.data,12);contact=(tr.data['force'].reshape(len(tr),5,3).norm(dim=-1)>.1).any(-1)
    idx=int(contact[a].nonzero()[0]);anchor=a[idx:idx+1];y,valid,ix=action_windows(tr.data,anchor,12);z=tr.data['q_reached'][ix.clamp_max(len(tr)-1)]
    truth=z if method in STATE_METHODS else (torch.cat((y,z),-1) if method=='visual_history_a2' else y)
    geometry=None
    if method in GEOMETRY_METHODS:
        objective=ReachedObjective(tr.metadata,c['loss']);geometry=slice_context(objective.visit(tr,a,w,seed=c['seed'],epoch=0,visit=0),idx,idx+1)
    receipts=[]
    for step in range(2):
        started=time.perf_counter();opt.zero_grad(set_to_none=True)
        conditions,_,_=model.encode(d,features,stop=int(anchor)+1,backend=False)
        loss=model.loss(conditions[anchor.to('cuda')],truth.to('cuda'),valid.to('cuda'),weight=w[idx:idx+1].to('cuda'),**({'geometry':geometry} if geometry is not None else {}))
        loss.backward();norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.));assert torch.isfinite(loss) and norm>0
        opt.step();ema.step(model);receipts.append(dict(step=step+1,loss=float(loss.detach()),gradient_norm=norm,seconds=time.perf_counter()-started))
        if step==0:
            snapshot=path(c['output'])/'short_recovery.pt';save(snapshot,dict(identity=identity(c,'frontend'),model=model.state_dict(),ema=averaged.state_dict(),optimizer=opt.state_dict(),rng=rng_state(),updates=1))
            saved=torch.load(snapshot,map_location='cpu',weights_only=False)
            assert saved['identity']==identity(c,'frontend')
            model.load_state_dict(saved['model'],strict=True);averaged.load_state_dict(saved['ema'],strict=True);opt.load_state_dict(saved['optimizer']);restore_rng(saved['rng'])
    # A1 backend uses the registered unmodified original geometric EMA; others
    # use this explicitly isolated short-trained frontend with its own identity.
    save(path(c['output'])/('short_frontend.pt' if c.get('frontend_reuse') else 'frontend.pt'),dict(identity=identity(c,'frontend'),model=model.state_dict(),ema=averaged.state_dict(),optimizer=opt.state_dict(),rng=rng_state(),epoch=0,position=0,deck=None,updates=2,report=receipts[-1]))
    assert ema.optimization_step==2
    atomic_json(path(c['output'])/'short_frontend_receipt.json',dict(method=method,trajectory=tr.identity,source_sha256=tr.entry['source_sha256'],anchor=int(anchor),shape=list(truth.shape),updates=receipts,strict_optimizer_and_ema_restore=True,EMA_updates=ema.optimization_step,formal_weights_unchanged=True))
    print(json.dumps(receipts))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args();run(a.config)
