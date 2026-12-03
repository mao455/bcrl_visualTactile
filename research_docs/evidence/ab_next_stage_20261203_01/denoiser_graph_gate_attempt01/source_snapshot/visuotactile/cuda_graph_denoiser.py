"""Opt-in CUDA graph denoiser; original FP32 parameters, lane RNG and DDIM stay unchanged."""
import time
import torch

class GraphDenoiser(torch.nn.Module):
    def __init__(self,original,horizon):
        super().__init__();self.original=original;self.horizon=horizon;self.graphs={};self.build_seconds={}
        self.original.eval().requires_grad_(False)
        if horizon not in (12,24):raise ValueError('Only explicit A/B H12 or H24')

    @torch.no_grad()
    def prime(self,batch,device):
        if batch not in (1,2):raise ValueError('Registered one/two-lane inference only')
        if batch in self.graphs:return
        began=time.perf_counter()
        sample=torch.zeros(batch,self.horizon,29,device=device,dtype=torch.float32)
        stamp=torch.zeros((),device=device,dtype=torch.int64)
        condition=torch.zeros(batch,512,device=device,dtype=torch.float32)
        stream=torch.cuda.Stream(device=device);stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for _ in range(3):self.original(sample,stamp,global_cond=condition)
        torch.cuda.current_stream(device).wait_stream(stream);torch.cuda.synchronize(device)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):output=self.original(sample,stamp,global_cond=condition)
        self.graphs[batch]=(graph,sample,stamp,condition,output)
        torch.cuda.synchronize(device);self.build_seconds[batch]=time.perf_counter()-began

    @torch.no_grad()
    def forward(self,sample,timestep,global_cond):
        batch=len(sample)
        if torch.is_grad_enabled() or sample.shape!=(batch,self.horizon,29) or sample.dtype!=torch.float32:
            raise ValueError('Inference-only fixed FP32 graph contract')
        if batch not in self.graphs:raise ValueError('Explicit pre-episode priming required')
        graph,x,t,c,y=self.graphs[batch]
        if timestep.shape!=t.shape or timestep.dtype!=t.dtype or global_cond.shape!=c.shape:
            raise ValueError('Graph input shape/dtype differs')
        x.copy_(sample);t.copy_(timestep);c.copy_(global_cond);graph.replay()
        return y.clone()


def install_controller(controller, saved, config):
    from pathlib import Path
    import json
    from .compact import sha256
    if set(config)!= {'version','gate_result','gate_sha256'} or config['version']!='ddim16_denoiser_cuda_graph_v1':
        raise ValueError('Unknown graph deployment profile')
    path=Path(config['gate_result'])
    if sha256(path)!=config['gate_sha256']:
        raise ValueError('Graph gate receipt changed')
    result=json.loads(path.read_text())
    if not result.get('passed') or result['implementation_sha256']!=sha256(__file__):
        raise ValueError('Graph implementation is not the measured candidate')
    reports={}
    for role,batched in controller.models.items():
        model=batched.lanes[0].model
        rows=[r for r in result['rows'] if r['role']==role]
        if len(rows)!=2 or {r['batch'] for r in rows}!={1,2} or len(batched.lanes)>2:
            raise ValueError('Graph gate must cover every supported batch')
        for row in rows:
            if (row['frontend_sha256']!=saved[role]['configuration']['base_sha256']
                    or row['H']!=model.horizon or row['ddim']!=16
                    or not row['rng_states_exact'] or row['max_error_rad']>1e-6):
                raise ValueError('Graph gate model/arithmetic identity differs')
        if any(c.model is not model for c in batched.lanes):
            raise ValueError('Graph batching requires shared immutable model')
        graph=GraphDenoiser(model.denoiser,model.horizon)
        for batch in (1,2):graph.prime(batch,next(model.parameters()).device)
        model.denoiser=graph
        reports[role]=dict(H=model.horizon,batches=[1,2],prime_seconds=graph.build_seconds,
            frontend_sha256=saved[role]['configuration']['base_sha256'])
    return dict(version=config['version'],gate_result=str(path),gate_sha256=config['gate_sha256'],
        implementation_sha256=sha256(__file__),roles=reports,student_actions_during_prime=0,
        scope='Pre-episode capture; original lane random draws and DDIM scheduler outside graph')
