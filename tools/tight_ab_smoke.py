"""Real-data A optimization and strict reload gate; disposable artifacts only."""
import argparse,time,json,tempfile
from pathlib import Path
import torch
from visuotactile.dual_training import make_model,load_config,move
from visuotactile.dual_data import Pool
from visuotactile.visual_history_b.features import load_or_build
from visuotactile.visual_history_a.objective import ReachedObjective,slice_context
from visuotactile.dual_temporal import overlap_weights,action_windows

def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cpu');args=p.parse_args();torch.set_num_threads(2)
    c=load_config('configs/visual_history_a.json');pool=Pool();tr=pool.trajectory(pool.ids('train')[0]);d=move(tr.data,args.device)
    features=move(load_or_build(tr,Path(c['feature_directory']),args.device),args.device)
    model=make_model(c).to(args.device);opt=model.optimizer();objective=ReachedObjective(tr.metadata,c.get("loss"))
    a,w,_=overlap_weights(tr.data,12);context=objective.visit(tr,a,w,seed=c['seed'],epoch=0,visit=0)
    # One real contact anchor, history includes every preceding arrived frame.
    phase=context['context']['stage'];idx=int((phase[a]==1).nonzero()[0])
    anchor=a[idx:idx+1];_,valid,ix=action_windows(tr.data,anchor,12);target=d['q_reached'][ix.to(args.device).clamp_max(len(tr)-1)]
    receipts=[]
    with tempfile.TemporaryDirectory(prefix='tight_a_gate_',dir='outputs') as tmp:
        for step in range(2):
            started=time.perf_counter();opt.zero_grad(set_to_none=True)
            condition,_,_=model.encode(d,features,stop=int(anchor)+1,backend=False)
            loss=model.loss(condition[anchor.to(args.device)],target,valid.to(args.device),weight=w[idx:idx+1].to(args.device),geometry=slice_context(context,idx,idx+1))
            loss.backward();norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.));assert torch.isfinite(loss) and norm>0
            opt.step();receipts.append(dict(loss=float(loss),gradient=norm,seconds=time.perf_counter()-started,parts=model.last_loss_parts))
            if step==0:
                file=Path(tmp)/'recovery.pt';torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict()),file)
                restored=torch.load(file,map_location=args.device,weights_only=False);model.load_state_dict(restored['model'],strict=True);opt.load_state_dict(restored['optimizer'])
    print(json.dumps(dict(device=args.device,actual_source=tr.identity,anchor=int(anchor),updates=receipts,strict_reload=True,temporary_files_removed=True)))
if __name__=='__main__':main()
