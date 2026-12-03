"""Freeze real trained sensor feedback and equal-update control for development."""
import copy,json,subprocess,time
import torch
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.models.native_dp import load_residual
from visuotactile.state_benchmark import dagger_policy_identity
from visuotactile.inference_planning import backend_planning_profile
from visuotactile.training_resources import atomic_json


def prepare():
    registrations=[]
    for role,k in [('A',6),('B',3)]:
        learning=ROOT/f'sensor_{role.lower()}_k{k:02d}_e08_attempt01'
        assert read(learning/'project_exit.json')['children_reaped']
        assert read(learning/'project_complete.json')['stages']==2
        counts=[]
        for variant,label in [('equal_update_control','control'),('sensor_geometry','geometry')]:
            path=learning/variant/role/'training/comparison_epoch_8.pt'
            saved=torch.load(path,map_location='cpu',weights_only=False)
            finished=read(path.parent/'finished.json')
            assert finished['target_reached'] and finished['control_tick_epochs']==8
            assert saved['updates']==finished['updates']==918
            assert finished['supervised_ticks']==132904
            counts.append((saved['updates'],finished['supervised_ticks'],finished['control_ticks']))
            model=load_residual(saved)
            assert hasattr(model,'sensor_geometry')==(label=='geometry')
            if label=='geometry':
                assert model.sensor_geometry.net[-1].weight.abs().max()>0
                assert saved['configuration']['sensor_geometry_cache_audit']['episodes']==78
            del model
            output=ROOT/f'sensor_eval_{role}_{label}_e08_attempt01'
            if output.exists():raise FileExistsError(output)
            pair=dagger_policy_identity(saved,str(path));profile=backend_planning_profile(saved,k)
            plan=copy.deepcopy(read(ROOT/f'matched_eval_{role}_k{k:02d}_attempt01/plan.json'))
            for case in plan['cases']:case['opportunity']='autonomous_'+variant+'_additional8epochs'
            plan.update(resource_root=str(output),pairs={role:pair},inference_planning={role:profile},variant=variant,
                sensor_geometry=saved['configuration'].get('sensor_geometry'),
                source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                source_sha256={str(p):sha256(p) for folder in ['tools','visuotactile'] for p in sorted((PROJECT/folder).rglob('*.py'))},
                utc=time.time(),selection='Preregistered fixed epoch8 for both variants; no validation selection',
                learning_registration_sha256=sha256(learning/'registration.json'))
            session=read(ROOT/'session.json');session.update(resource_root=str(output),owned_worker_roots=[str(output)],planning_hz=60/k)
            output.mkdir();atomic_json(output/'plan.json',plan);atomic_json(output/'session.json',session)
            job=PROJECT/'configs/experiments/ab_next_stage_20261203'/f'{output.name}.json'
            atomic_json(job,dict(version='tight_project_job_v1',operation='evaluate',resource_root=str(output),
                stages=[dict(entry='evaluate',args=['--output',str(output)])]))
            registrations.append(dict(role=role,variant=variant,root=str(output),job=str(job),pair=pair))
        assert counts[0]==counts[1],counts
    atomic_json(ROOT/'sensor_evaluation_registration.json',dict(jobs=registrations,utc=time.time(),
        opportunities=32,development_families=read(ROOT/'registration.json')['seeds']['development'],
        retry_policy=read(ROOT/'registration.json')['retry_policy'],final_test_opened=False,
        scheduling='At most two independent owners with two lanes each; same GPU; retain every attempt'))
    print(json.dumps([dict(role=x['role'],variant=x['variant'],job=x['job']) for x in registrations]))

if __name__=='__main__':prepare()
