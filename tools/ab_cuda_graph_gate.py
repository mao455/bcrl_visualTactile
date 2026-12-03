"""Prepared offline gate. Run only with a registered canonical owner and free capacity."""
import gc,json,time,sys
from pathlib import Path
import numpy as np
import torch
from tools.ab_next_stage import ROOT,read
from tools.tight_fresh_train import inputs
from visuotactile.models.native_dp import load_policy
from visuotactile.continuous_vision import encode_dense
from visuotactile.native_data import Episode
from visuotactile.precision import state_fp32,snapshot
from visuotactile.state_resources import lease_for
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.cuda_graph_denoiser import GraphDenoiser


def run(output):
    state_fp32();torch.set_num_threads(2);lease=lease_for(output)
    result=[]
    for role,h in [('A',24),('B',12)]:
        learning=ROOT/f'correction_r01_{role}_e60_recovery01'
        assert read(learning/'project_exit.json')['children_reaped']
        front=learning/role/'training/milestone_epoch_60.pt'
        with lease.block():
            dr,data,records,stats=inputs(learning,role)
            payload=torch.load(front,map_location='cpu',weights_only=False)
            model=load_policy(payload,'cuda').requires_grad_(False)
            assert model.horizon==h
            identity=data['splits']['train'][0];episode=Episode(dr,identity,'I-HistoryDP')
            with torch.no_grad():conditions,_=encode_dense(model,records[identity],episode=episode,stop=25)
            assert conditions.shape==(3,512)
            original=model.denoiser;candidate=GraphDenoiser(original,h)
            for batch in [1,2]:candidate.prime(batch,'cuda')
            for batch in [1,2]:
                eager_rng=[torch.Generator(device='cuda').manual_seed(7093+i) for i in range(batch)]
                graph_rng=[torch.Generator(device='cuda').manual_seed(7093+i) for i in range(batch)]
                timings=[];errors=[];exact=[]
                for trial in range(15):
                    lease.check();condition=conditions[(torch.arange(batch,device='cuda')+trial)%3].contiguous()
                    outputs={};elapsed={}
                    order=['eager','graph'] if trial%2==0 else ['graph','eager']
                    for name in order:
                        model.denoiser=original if name=='eager' else candidate
                        torch.cuda.synchronize();begin=time.perf_counter()
                        outputs[name]=model.predict(condition,eager_rng if name=='eager' else graph_rng,scheduler_index_mode='host')
                        torch.cuda.synchronize();elapsed[name]=time.perf_counter()-begin
                    assert all(torch.equal(a.get_state(),b.get_state()) for a,b in zip(eager_rng,graph_rng))
                    delta=(outputs['eager']-outputs['graph']).abs();error=float(delta.max());errors.append(error);exact.append(torch.equal(outputs['eager'],outputs['graph']))
                    assert torch.isfinite(delta).all() and error<=1e-6,'Graph plan drift exceeds registered1e-6rad tolerance'
                    if trial>=3:timings.append(elapsed)
                result.append(dict(role=role,H=h,batch=batch,real_training_history=identity,frontend_sha256=sha256(front),
                    ddim=16,precision=snapshot(),rng_states_exact=True,plans_exact=all(exact),max_error_rad=max(errors),
                    measured_calls=len(timings),prime_s=candidate.build_seconds[batch],
                    wall={name:dict(p50=float(np.quantile([x[name] for x in timings],.5)),p95=float(np.quantile([x[name] for x in timings],.95))) for name in ['eager','graph']},
                    scope='Synchronized full DDIM16 predict including original lane noise, graph copies/replays and original scheduler; excludes perception, feedback, physics/render'))
            model.denoiser=original
            del candidate,model,payload,records,episode,conditions,outputs,delta,original
            gc.collect();torch.cuda.empty_cache()
    from visuotactile import cuda_graph_denoiser
    atomic_json(output/'result.json',dict(passed=True,utc=time.time(),rows=result,
        implementation_sha256=sha256(cuda_graph_denoiser.__file__),
        autonomous_evaluation_performed=False,implementation='Denoiser CUDA graph only; same parameters FP32/DDIM16, original independent per-lane sampling outside graph'))

if __name__=='__main__':run(Path(sys.argv[1]).resolve())
