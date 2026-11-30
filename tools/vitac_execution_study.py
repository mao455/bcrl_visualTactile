"""Finite execution-interface study utilities; native jobs still run all physics."""
import argparse
import copy
import gc
from pathlib import Path
import shutil
import time
import numpy as np
import torch
from visuotactile.vitac_data import read_json
from visuotactile.vitac_training import sha,seed_all,atomic_torch,dataset
from visuotactile.training_resources import atomic_json

PROJECT=Path(__file__).resolve().parents[1]
OLD=PROJECT/'outputs/visuotactile/run/vitacformer_readout_20261129_01'
MODES={'author10':dict(mode='author',planning_hz=10),'real10':dict(mode='real_history',planning_hz=10),
       'latest10':dict(mode='latest',planning_hz=10),'latest60':dict(mode='latest',planning_hz=60)}


def prepare(root):
    from visuotactile.vitac_execution import execution_config
    from visuotactile.vitac_model import make_policy
    from visuotactile.vitac_evaluation import register
    from visuotactile.vitac_acceptance import input_parity
    data=root/'data';data.mkdir()
    for name in ('records.pt','normalization.json','data_contract.json','prepare_complete.json'):
        shutil.copy2(OLD/'data'/name,data/name)
    (data/'rgb180x320').symlink_to(OLD/'data/rgb180x320',target_is_directory=True)
    shutil.copy2('configs/vitacformer_environment.json',root/'environment.json')
    cfg=read_json('configs/vitacformer_author_first.json')
    cfg.update(version='vitacformer_execution_seed1_v1',seed=1)
    atomic_json(PROJECT/'configs/vitacformer_execution_training.json',cfg)
    for name,mode in MODES.items():
        atomic_json(PROJECT/f'configs/vitacformer_execution_{name}.json',execution_config(mode))
    evaluation=read_json('configs/vitacformer_readout_evaluation.json')
    evaluation.update(version='vitacformer_execution_final32_v1',test_seeds=list(range(291131000,291131032)),
        roles=['author10','latest60','B'],training_roles=['candidate'],max_physical_lanes=2)
    atomic_json(PROJECT/'configs/vitacformer_execution_evaluation.json',evaluation)
    register(root,PROJECT/'configs/vitacformer_execution_evaluation.json')
    locked=read_json(OLD/'first/locked_config.json')|cfg
    locked.update(initialization='torchvision ResNet18 IMAGENET1K_V1; all other parameters fresh seed1')
    seed_all(1);policy=make_policy(0)
    initial={k:v.detach().cpu().clone() for k,v in policy.model.state_dict().items()}
    atomic_torch(root/'initial_state.pt',dict(model=initial,seed=1,readout=0))
    names=dict(trainable=[k for k,v in policy.model.named_parameters() if v.requires_grad],frozen=[k for k,v in policy.model.named_parameters() if not v.requires_grad])
    del policy;gc.collect();torch.cuda.empty_cache()
    seed_all(1);policy=make_policy(0)
    assert all(torch.equal(initial[k],v.cpu()) for k,v in policy.model.state_dict().items())
    old=torch.load(OLD/'initial_state.pt',map_location='cpu',weights_only=False)['model']
    changed=[k for k in initial if not torch.equal(initial[k],old[k])]
    assert changed and all(torch.equal(v,old[k]) for k,v in initial.items() if 'backbones' in k)
    atomic_json(root/'initialization_audit.json',dict(seed=1,new_sha256=sha(root/'initial_state.pt'),
        same_seed_independent_rebuild_exact=True,different_from_seed0=changed,imagenet_backbone_identical=True,**names))
    del policy,initial,old;gc.collect();torch.cuda.empty_cache()
    candidate=root/'candidate';candidate.mkdir()
    for name in ('records.pt','normalization.json','rgb180x320','data_contract.json'):(candidate/name).symlink_to(Path('../data')/name)
    locked.update(initial_state=str(root/'initial_state.pt'),initial_state_sha256=sha(root/'initial_state.pt'),
        acceptance_paths=[str(data/'small_acceptance_complete.json'),str(root/'aggregation_development/acceptance.json')])
    atomic_json(candidate/'locked_config.json',locked)
    input_parity(data);input_parity(data,MODES['latest60'])
    records=torch.load(data/'records.pt',map_location='cpu',weights_only=False)
    assert len(records)==262 and len({str(Path(r['entry']['path']).resolve()) for r in records.values()})==262
    assert len(dataset(data,'train'))==60928 and len(dataset(data,'validation'))==1843
    prior=read_json(OLD/'raw_source_protection_audit.json')['files'];rows=[]
    for row in prior:
        actual=sha(row['path']);assert actual==row['expected_sha256'],row['path']
        rows.append(dict(row,actual_sha256=actual,passed=True))
        atomic_json(root/'source_hash_progress.json',dict(checked=len(rows),total=262,utc=time.time()))
    atomic_json(root/'raw_source_protection_audit.json',dict(passed=True,files=rows))
    atomic_json(data/'small_acceptance_complete.json',dict(passed=True,raw_sources=262,train_anchors=60928,validation_anchors=1843,seed=1,policy_updates=0))
    dev=copy.deepcopy(evaluation);pairs={}
    for role,layer in [('first',0),('last',6)]:
        for name in (['author10','real10','latest10','latest60'] if role=='first' else ['author10','real10']):
            p=OLD/role/'training/epoch60.pt'
            pairs[role+'_'+name]=dict(policy_kind='vitacformer',checkpoint=str(p),checkpoint_sha256=sha(p),
                execution_adapter=evaluation['baseline']['execution_adapter'],decoder_readout=layer,
                execution=execution_config(MODES[name]),selection='frozen previous epoch60; interface development')
    dev.update(execution_pairs=pairs,roles=list(pairs))
    atomic_json(PROJECT/'configs/vitacformer_execution_development.json',dev)
    atomic_json(root/'prepare_complete.json',dict(passed=True,utc=time.time(),new_data_collection=0))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('operation',choices=['prepare','rebuild-cache']);p.add_argument('--root',type=Path,required=True)
    a=p.parse_args();root=a.root.resolve()
    if a.operation=='prepare':prepare(root)
    else:
        from visuotactile.vitac_data import cache_images
        records=torch.load(root/'data/records.pt',map_location='cpu',weights_only=False)
        cache_images(records,root/'data/rgb180x320')


if __name__=='__main__':main()
