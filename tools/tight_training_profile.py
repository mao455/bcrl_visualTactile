"""Real-data complete optimizer-step timing with CUDA module events."""
import argparse,json,time,subprocess
from pathlib import Path
import torch
import visuotactile.dual_training as training
from visuotactile.dual_data import atomic_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--method',required=True);p.add_argument('--microbatch',type=int,required=True);p.add_argument('--updates',type=int,default=2);a=p.parse_args()
    c=training.load_config(f'configs/{a.method}.json');c.update(output=f'outputs/profiling/{a.method}_m{a.microbatch}_optimized',microbatch=a.microbatch)
    events={};active={};factory=training.make_model
    def make(config):
        m=factory(config)
        modules={'denoiser':m.denoiser}
        if a.method=='implicitrdp_fp':modules.update(slow=m.slow,force=m.fast.rnn)
        else:modules.update(vision=m.vision.rgb,visual_memory=m.visual_gru)
        for name,module in modules.items():
            def pre(mod,args,name=name):
                e=torch.cuda.Event(enable_timing=True);e.record();active[name]=e
            def post(mod,args,result,name=name):
                e=torch.cuda.Event(enable_timing=True);e.record();events.setdefault(name,[]).append((active.pop(name),e))
            module.register_forward_pre_hook(pre);module.register_forward_hook(post)
        return m
    training.make_model=make;start=time.perf_counter();report=training.train(c,max_updates=a.updates)
    torch.cuda.synchronize();report.update(total_seconds=time.perf_counter()-start,module_forward_ms={k:sum(x.elapsed_time(y) for x,y in v) for k,v in events.items()},config=c)
    atomic_json(Path(c['output'])/'profile.json',report);print(json.dumps(report),flush=True)

if __name__=='__main__':main()
