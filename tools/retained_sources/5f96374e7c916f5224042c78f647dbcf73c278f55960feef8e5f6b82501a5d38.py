import copy,json,time,subprocess
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
gate=ROOT/'denoiser_graph_gate_attempt02'
assert read(gate/'project_exit.json')['children_reaped'] and read(gate/'result.json')['passed']
assert all(x['plans_exact'] and x['rng_states_exact'] for x in read(gate/'result.json')['rows'])
for role in 'AB':
    source=ROOT/f'correction_r01_eval_{role}_e60_attempt01'
    assert read(source/'project_exit.json')['children_reaped']
    out=ROOT/f'graph_eval_{role}_e60_attempt01';out.mkdir(exist_ok=False)
    plan=copy.deepcopy(read(source/'plan.json'))
    plan.update(resource_root=str(out),utc=time.time(),
        denoiser_cuda_graph=dict(version='ddim16_denoiser_cuda_graph_v1',gate_result=str(gate/'result.json'),gate_sha256=sha256(gate/'result.json')),
        source_sha256={str(p):sha256(p) for folder in ['tools','visuotactile'] for p in sorted((PROJECT/folder).rglob('*.py'))},
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        selection='Same complete correction60 weights, H/K/DDIM16/FP32 and opened development cases; measured graph denoiser only; no test access')
    for case in plan['cases']:case['opportunity']='autonomous_denoiser_graph_execution_check'
    session=read(source/'session.json');session.update(resource_root=str(out),owned_worker_roots=[str(out)])
    atomic_json(out/'plan.json',plan);atomic_json(out/'session.json',session)
    job=PROJECT/'configs/experiments/ab_next_stage_20261203'/f'{out.name}.json'
    atomic_json(job,dict(version='tight_project_job_v1',operation='evaluate',resource_root=str(out),
        stages=[dict(entry='evaluate',args=['--output',str(out)])]))
    print(json.dumps(dict(role=role,job=str(job))))
