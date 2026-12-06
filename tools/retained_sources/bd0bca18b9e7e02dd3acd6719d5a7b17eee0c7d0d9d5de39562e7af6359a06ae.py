"""Install and register the optional measured optimization after current owners close."""
import json,shutil,time
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
stage=ROOT/'staging'
for role in 'AB':
    for name in [f'correction_r01_{role}_e60_recovery01',f'correction_r01_eval_{role}_e60_attempt01']:
        assert read(ROOT/name/'project_exit.json')['children_reaped'],name
for name,digest in read(stage/'graph_install_source_bindings.json').items():
    assert sha256(PROJECT/name)==digest,'Source changed since review: '+name
for source,target in [('cuda_graph_denoiser.py','visuotactile/cuda_graph_denoiser.py'),('ab_cuda_graph_gate.py','tools/ab_cuda_graph_gate.py')]:
    dest=PROJECT/target
    assert not dest.exists(),target
    shutil.copyfile(stage/source,dest)
p=PROJECT/'tools/tight_project.py';s=p.read_text()
needle='ENTRIES = {'
assert s.count(needle)==1
s=s.replace(needle,needle+'\n    "ab_cuda_graph_gate": ("prepare", "tools.ab_cuda_graph_gate", []),')
p.write_text(s)
p=PROJECT/'visuotactile/queued_rollout.py';s=p.read_text()
needle='            render=RenderLanes(env)'
assert s.count(needle)==1
hook='''            if plan.get('denoiser_cuda_graph') is not None:
                from .cuda_graph_denoiser import install_controller
                graph_receipt=install_controller(controller,saved,plan['denoiser_cuda_graph'])
                atomic_json(output/'denoiser_cuda_graph.json',graph_receipt)
                metadata['denoiser_cuda_graph']=graph_receipt
'''
p.write_text(s.replace(needle,hook+needle))
out=ROOT/'denoiser_graph_gate_attempt01';out.mkdir(exist_ok=False)
session=read(ROOT/'session.json');session.update(resource_root=str(out),owned_worker_roots=[str(out)])
atomic_json(out/'session.json',session)
atomic_json(out/'registration.json',dict(utc=time.time(),roles=['A','B'],batches=[1,2],H={'A':24,'B':12},
    tolerance_rad=1e-6,ddim=16,precision='FP32',trials=15,warmup=3,alternating_order=True,
    original_lane_rng_and_scheduler=True,training_history_only=True,autonomous_evaluation=False,
    purpose='Actual synchronized full DDIM predict equivalence and latency gate before optional autonomous deployment',
    source_sha256={name:sha256(PROJECT/name) for name in ['tools/ab_cuda_graph_gate.py','visuotactile/cuda_graph_denoiser.py','tools/tight_project.py','visuotactile/queued_rollout.py']}))
job=PROJECT/'configs/experiments/ab_next_stage_20261203/denoiser_graph_gate_attempt01.json'
atomic_json(job,dict(version='tight_project_job_v1',operation='prepare',resource_root=str(out),
    stages=[dict(entry='ab_cuda_graph_gate',args=[str(out)])]))
print(json.dumps(dict(job=str(job),root=str(out))))
