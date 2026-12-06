"""Unexecuted CUDA graph denoiser candidate; no model, RNG or DDIM changes."""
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
