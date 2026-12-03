"""Register the fixed epoch-eight matched backends on already opened development."""
import copy
import json
import time

import torch

from tools.ab_next_stage import ROOT, PROJECT, read
from visuotactile.compact import sha256
from visuotactile.inference_planning import backend_planning_profile
from visuotactile.state_benchmark import dagger_policy_identity
from visuotactile.training_resources import atomic_json


def prepare():
    learning = ROOT / 'matched_h24_e08_recovery01'
    assert read(learning / 'project_exit.json')['children_reaped']
    assert read(learning / 'project_complete.json')['stages'] == 6
    registrations = []
    for role, stride in [('A', 6), ('B', 3)]:
        output = ROOT / f'matched_eval_{role}_k{stride:02d}_attempt01'
        if output.exists():
            raise FileExistsError('Preserve attempted evaluation identity: ' + str(output))
        backend = learning / role / 'backend' / role / 'training'
        completed = read(backend / 'finished.json')
        checkpoint = backend / 'comparison_epoch_8.pt'
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        assert completed['target_reached'] and completed['control_tick_epochs'] == 8
        assert saved['updates'] == completed['updates'] == 918
        pair = dagger_policy_identity(saved, str(checkpoint))
        profile = backend_planning_profile(saved, stride)
        assert profile['training_cache_stride'] == stride
        templates = [read(ROOT / f'cadence_k{stride:02d}_{part}_attempt01/plan.json')
                     for part in ('first4', 'last4')]
        plan = copy.deepcopy(templates[0])
        cases = [copy.deepcopy(case) for template in templates for case in template['cases']
                 if case['role'] == role]
        expected = read(ROOT / 'registration.json')['seeds']['development']
        assert [case['spec']['seed'] for case in cases] == expected
        for case in cases:
            case.update(opportunity='autonomous_matched_backend_epoch8', video=False)
        plan.update(pairs={role:pair}, inference_planning={role:profile}, cases=cases,
                    resource_root=str(output), source_sha256={str(p):sha256(p)
                    for folder in ('tools','visuotactile') for p in sorted((PROJECT/folder).rglob('*.py'))},
                    source_commit=__import__('subprocess').check_output(['git','rev-parse','HEAD'],text=True).strip(),
                    utc=time.time(), selection='Fixed comparison_epoch_8.pt, no validation checkpoint selection',
                    learning_registration_sha256=sha256(learning/'registration.json'),
                    parallel_registration='Two independent owners, one A and one B, two lanes each; same GPU shared; each retains independent episode RNG and observations')
        session = read(ROOT/'session.json')
        session.update(resource_root=str(output), owned_worker_roots=[str(output)], planning_hz=60/stride)
        output.mkdir()
        atomic_json(output/'session.json',session)
        atomic_json(output/'plan.json',plan)
        job = PROJECT / 'configs/experiments/ab_next_stage_20261203' / (output.name+'.json')
        atomic_json(job,dict(version='tight_project_job_v1',operation='evaluate',resource_root=str(output),
            stages=[dict(entry='evaluate',args=['--output',str(output)])]))
        registrations.append(dict(role=role,root=str(output),job=str(job),pair=pair,cases=len(cases)))
    atomic_json(ROOT/'matched_evaluation_registration.json',dict(utc=time.time(),jobs=registrations,
        retries=read(ROOT/'registration.json')['retry_policy'],final_test_opened=False))
    print(json.dumps(registrations,indent=2))


if __name__ == '__main__':
    prepare()
