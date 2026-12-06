from pathlib import Path
import json,hashlib
base=Path('outputs/visuotactile/run/ab_next_stage_20261203_01/staging')
s=(base/'graph_denoiser_candidate.py').read_text()
s=s.replace('"""Unexecuted CUDA graph denoiser candidate; no model, RNG or DDIM changes."""','"""Opt-in CUDA graph denoiser; original FP32 parameters, lane RNG and DDIM stay unchanged."""')
s += '''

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
'''
(base/'cuda_graph_denoiser.py').write_text(s)
s=(base/'graph_gate_candidate.py').read_text()
s=s.replace('from graph_denoiser_candidate import GraphDenoiser','from visuotactile.cuda_graph_denoiser import GraphDenoiser')
s=s.replace('atomic_json(output/\'result.json\',dict(passed=True,utc=time.time(),rows=result,',
'''from visuotactile import cuda_graph_denoiser
    atomic_json(output/'result.json',dict(passed=True,utc=time.time(),rows=result,
        implementation_sha256=sha256(cuda_graph_denoiser.__file__),''')
s=s.replace("implementation='Denoser CUDA graph only;","implementation='Denoiser CUDA graph only;")
(base/'ab_cuda_graph_gate.py').write_text(s)
files=['tools/tight_project.py','visuotactile/queued_rollout.py']
before={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files}
(base/'graph_install_source_bindings.json').write_text(json.dumps(before,indent=2))
