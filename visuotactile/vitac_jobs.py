"""Create explicit finite jobs for the shared project entry, including clean clones."""
import copy
from pathlib import Path
import time
from .training_resources import atomic_json
from .vitac_data import read_json


def session(root,owner,phase,*,hours,environment,configuration,resume=False,evaluation_config='configs/vitacformer_evaluation.json'):
    root=Path(root).resolve();owner=Path(owner).resolve();root.mkdir(parents=True,exist_ok=True)
    if not 0<hours<=72:raise ValueError('An explicit finite duration in (0,72] hours is required')
    if owner.exists():raise FileExistsError('Preserve attempted owner identities; choose a fresh session root')
    env=read_json(environment);now=time.time();owner.mkdir(parents=True)
    for key in ('expert_checkpoint','dino_checkpoint'):env[key]=str(Path(env[key]).expanduser().resolve())
    env.update(version='vitacformer_finite_job_session_v1',started_utc=now,deadline=now+hours*3600,
        training_deadline=now+hours*3600,collection_deadline=now+hours*3600,cache_deadline=now+hours*3600,
        resource_root=str(owner),owned_worker_roots=[str(root)],authorization='Explicit user-directed registered-pool ViTacFormer migration; no new collection or automatic model promotion')
    if resume:
        binding=read_json(root/'training_session_binding.json')
        env['deadline']=env['training_deadline']=min(env['deadline'],binding['deadline'])
        if env['deadline']<=now:raise ValueError('Original finite training deadline expired')
    atomic_json(owner/'session.json',env)
    if not (root/'environment.json').exists():atomic_json(root/'environment.json',read_json(environment))
    cfgarg=['--config',str(Path(configuration).resolve())]
    common=['--root',str(root),*cfgarg]
    if phase=='prepare':
        operation='prepare';stages=[dict(entry='vitac_'+name,args=common) for name in ('prepare','check','profile')]
    elif phase=='train':
        operation='train';args=common+['--session-root',str(owner)]+(['--resume'] if resume else [])
        stages=[dict(entry='vitac_train',args=args)]
        if not resume:atomic_json(root/'training_session_binding.json',dict(deadline=env['deadline'],initial_owner=str(owner)))
    elif phase in ('development','test','aggregation_development'):
        operation='evaluate';cfg=copy.deepcopy(read_json(evaluation_config))
        cfg.update(stage=phase,resource_root=str(owner));atomic_json(owner/'evaluation.json',cfg)
        stages=[dict(entry='vitac_evaluate',args=common+['--plan',str(owner/'evaluation.json')])]
    else:raise ValueError('Explicit prepare/train/development/test phase required')
    job=dict(version='tight_project_job_v1',operation=operation,resource_root=str(owner),stages=stages)
    atomic_json(owner/'job.json',job);return job
