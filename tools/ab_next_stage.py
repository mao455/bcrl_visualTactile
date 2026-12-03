"""Independent December A/B window and preregistered cadence development."""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import time

from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT/'outputs/visuotactile/run/ab_next_stage_20261203_01'
SOURCE = PROJECT/'outputs/visuotactile/run/tight_long_20261117_01/round05/learning'


def read(path):
    return json.loads(Path(path).read_text())


def register():
    if (ROOT/'registration.json').exists():
        return read(ROOT/'registration.json')
    window = read(ROOT/'window.json')
    seeds = dict(development=list(range(291203000, 291203008)),
        training_reserve=list(range(291203100, 291203124)),
        final_reserve=list(range(291203200, 291203232)))
    # Read registration metadata only, never the trajectories/results of sealed tests.
    query = subprocess.run(['rg', '-l', '--no-ignore',
        r'"seed"\s*:\s*291203[012][0-9][0-9]\b',
        'configs', 'research_docs', 'outputs/visuotactile/run',
        '--glob', '*registration*.json', '--glob', 'plan.json', '--glob', '*registry*.json'],
        cwd=PROJECT, capture_output=True, text=True)
    if query.returncode not in (0, 1):
        raise RuntimeError(query.stderr)
    if query.stdout.strip():
        raise ValueError('Proposed new seed already registered: '+query.stdout)
    registration = dict(version='ab_next_stage_20261203_v1', registered_utc=time.time(),
        window=window, seeds=seeds, first_cadence_families=seeds['development'][:4],
        first_matrix=dict(roles=['A','B'],horizon=24,planning_stride=[12,6,3],ddim=16,
            lanes=2,precision='unified_fp32',physics_hz=120,control_hz=60,backend_hz=60,
            physics_device='cpu',camera_backend='standard',queued_gpu_observations=True),
        final_planned_families_per_policy=32,final_open_after_models_and_selection_frozen=True,
        baseline_models=read(ROOT/'provenance/accepted_models.json'),
        retry_policy=dict(max_attempts_per_opportunity=3,startup_timeout_s=300,
            stalled_active_worker_s=300,physical_failures_never_retried=True,
            illegal_initializations_never_replaced=True,
            eligibility='Technical initialization or worker error only; retain each attempt; never retry a completed physical failure'),
        selection='Development only: strict full success, retained successes, earliest failure stage and measured latency; no independent-final feedback',
        historical_exclusions=[28851000,28851006],
        registration_search=dict(returncode=query.returncode,matching_files=query.stdout,
            scope='seed fields in plan/registration/registry metadata; no sealed trajectory or outcome payload'),
        patch_provenance='Exact attachment archive/patch absent; implementation reconstructed locally from the complete supplied prompt, not certified as attachment patch',
        authority='Current workspace, new finite run only; existing uncommitted sensor bridge snapshot preserved')
    atomic_json(ROOT/'registration.json',registration)
    old=read(SOURCE/'session.json')
    session={k:copy.deepcopy(old[k]) for k in ('resource_policy','resources','expert_checkpoint','expert_sha256',
        'dino_checkpoint','dino_sha256','precision_policy','camera_content_validation','domain','layout')}
    session.update(version='ab_next_stage_session_v1',started_utc=window['started_utc'],deadline=window['deadline'],
        cache_deadline=window['deadline'],training_deadline=window['deadline'],offline_deadline=window['deadline'],
        collection_deadline=window['deadline'],reserve_bytes=24*2**30,resource_root=str(ROOT),owned_worker_roots=[str(ROOT)],
        visual_stride=1,control_hz=60,planning_hz=5,authorization='User 20261203 next-stage 48h A/B learning and independent evaluation')
    atomic_json(ROOT/'session.json',session)
    reference=ROOT/'reference';reference.mkdir()
    for role in ('A','B'):
        (reference/role).symlink_to(SOURCE/role,target_is_directory=True)
    atomic_json(reference/'session.json',session)
    return registration


def prepare_cadence(stride, subset="first4"):
    from tools.tight_fresh_batch_run import prepare
    from visuotactile.training_expansion import configuration_for_layout
    from visuotactile.narrow_data import direct_configuration
    from scripts.tight_layout_20261116.pilot import displacement
    registration=register()
    families=registration['seeds']['development'][:4] if subset=='first4' else registration['seeds']['development'][4:]
    root=ROOT/f'cadence_k{stride:02d}_{subset}_attempt01'
    prepare(ROOT/'reference',root,lanes=2,count=4,seed=families[0],
        planning_stride=stride,queued_gpu=True)
    session=read(root/'session.json');session.update(resource_root=str(root),owned_worker_roots=[str(root)],planning_hz=60/stride)
    atomic_json(root/'session.json',session)
    layout=dict(version='peg_spacing_reset_v1',distance_m=.1,
        translation_xy_m=displacement(session['domain'],.1).tolist(),hole_unchanged=True)
    plan=read(root/'plan.json')
    for case in plan['cases']:
        spec=case['spec'];seed=spec['seed'];plain=direct_configuration(session['domain'],seed)
        reset=configuration_for_layout(session['domain'],seed,layout)
        spec.update(family=f'ab_next_development_{seed}',narrow_reset=reset,layout=layout,
            reset_admission=dict(unshifted_object_xy_m=plain['fixed_start_pose'][:2],
                object_xy_m=reset['fixed_start_pose'][:2],hole_xy_m=[reset['hole_x_range'][0],reset['hole_y_range'][0]],
                displacement_xy_m=layout['translation_xy_m'],tolerance_m=1e-5))
        case.update(video=False,opportunity='autonomous_cadence')
    plan.update(resource_root=str(root),paired_queue=True,expert_permission=False,
        cadence_profile=dict(version='synchronized_cadence_wall_v1',warmup_ticks=12),
        registration=str(ROOT/'registration.json'),registration_sha256=sha256(ROOT/'registration.json'),
        sampler_policy='Independent per-lane generator; paired queue seeds once per episode, never at replanning; K-dependent draw counts retained')
    atomic_json(root/'plan.json',plan)
    job=dict(version='tight_project_job_v1',operation='evaluate',resource_root=str(root),
        stages=[dict(entry='evaluate',args=['--output',str(root)])])
    config=PROJECT/'configs/experiments/ab_next_stage_20261203'/f'cadence_k{stride:02d}_{subset}_attempt01.json'
    config.parent.mkdir(parents=True,exist_ok=True);atomic_json(config,job)
    print(json.dumps(dict(job=str(config),root=str(root),cases=len(plan['cases']),stride=stride)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['register','prepare-cadence'])
    p.add_argument('--stride',type=int,choices=[12,6,3],default=12)
    p.add_argument('--subset',choices=['first4','last4'],default='first4')
    a=p.parse_args()
    if a.stage=='register':
        registration=register();print(json.dumps(dict(seeds=registration['seeds'],window=registration['window'])))
    else:prepare_cadence(a.stride,a.subset)


if __name__=='__main__':main()
