"""Freeze fixed rear60 dual-geometry policies for the already-open development families."""
import copy,json,subprocess,time
import torch
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.state_benchmark import dagger_policy_identity
from visuotactile.inference_planning import backend_planning_profile
from visuotactile.training_resources import atomic_json


def prepare(role):
    k=6 if role=='A' else 3;h=24 if role=='A' else 12
    front_learning=ROOT/f'front_geometry_{role}_e60_attempt01'
    learning=ROOT/f'dual_geometry_{role}_rear60_attempt01'
    assert read(learning/'project_exit.json')['children_reaped'] and read(learning/'project_complete.json')['stages']==1
    front=front_learning/role/'training/milestone_epoch_60.pt';checkpoint=learning/role/'training/comparison_epoch_60.pt'
    finished=read(front_learning/role/'training/finished.json');assert finished['complete'] and finished['epochs']==60 and finished['updates']==2340
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False);assert saved['contract']['horizon']==h and saved['updates']>0
    pair=dagger_policy_identity(saved,str(checkpoint));assert pair['frontend_sha256']==sha256(front)
    frontend=torch.load(front,map_location='cpu',weights_only=False)
    from visuotactile.frontend_sensor import load
    assert frontend['configuration']['frontend_sensor_geometry']==load(front_learning)
    from visuotactile.sensor_feedback import profile as sensor_profile
    assert saved['configuration']['sensor_geometry']==sensor_profile(ROOT/'sensor_geometry_cache_correction_v1')
    profile=backend_planning_profile(saved,k)
    out=ROOT/f'dual_geometry_eval_{role}_e60_attempt01';out.mkdir(exist_ok=False)
    plan=copy.deepcopy(read(ROOT/f'matched_eval_{role}_k{k:02d}_attempt01/plan.json'))
    for case in plan['cases']:case['opportunity']='autonomous_dual_geometry_fixed_front60_rear60'
    assert [c['spec']['seed'] for c in plan['cases']]==read(ROOT/'registration.json')['seeds']['development']
    plan.update(pairs={role:pair},inference_planning={role:profile},resource_root=str(out),
        source_sha256={str(p):sha256(p) for folder in ['tools','visuotactile'] for p in sorted((PROJECT/folder).rglob('*.py'))},
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),utc=time.time(),
        selection='Frozen previous frontend60 plus fixed geometry rear60, unchanged opened development families; no expert or final-test access',
        learning_registration_sha256=sha256(learning/'registration.json'))
    session=read(ROOT/'session.json');session.update(resource_root=str(out),owned_worker_roots=[str(out)],planning_hz=60/k)
    atomic_json(out/'session.json',session);atomic_json(out/'plan.json',plan)
    job=PROJECT/'configs/experiments/ab_next_stage_20261203'/f'{out.name}.json'
    atomic_json(job,dict(version='tight_project_job_v1',operation='evaluate',resource_root=str(out),stages=[dict(entry='evaluate',args=['--output',str(out)])]))
    print(json.dumps(dict(role=role,output=str(out),job=str(job),pair=pair)))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('role',choices=['A','B']);a=p.parse_args();prepare(a.role)
