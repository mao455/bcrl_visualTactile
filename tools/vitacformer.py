"""Shared configuration-driven ViTacFormer preparation, training and evaluation."""
import argparse
from pathlib import Path
from visuotactile.vitac_data import read_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('operation',choices=['session','prepare','check','profile','train','register','evaluate','expert-worker','report'])
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--config',type=Path,default=Path('configs/vitacformer_tight.json'))
    p.add_argument('--session-root',type=Path)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--plan',type=Path)
    p.add_argument('--phase',choices=['prepare','train','development','test','aggregation_development'])
    p.add_argument('--hours',type=float)
    p.add_argument('--evaluation-config',type=Path,default=Path('configs/vitacformer_evaluation.json'))
    p.add_argument('--environment',type=Path,default=Path('configs/vitacformer_environment.json'))
    a=p.parse_args();config=read_json(a.config)
    if a.operation=='session':
        from visuotactile.vitac_jobs import session
        if a.session_root is None or a.phase is None or a.hours is None:p.error('session requires --session-root --phase --hours')
        print(session(a.root,a.session_root,a.phase,hours=a.hours,environment=a.environment,configuration=a.config,resume=a.resume,evaluation_config=a.evaluation_config))
    elif a.operation in ['prepare','check','profile','train']:
        from visuotactile.vitac_training import sha
        if sha(config['pool'])!=config['pool_sha256']:raise ValueError('Registered pool manifest SHA changed')
        from visuotactile import vitac_training as task
        if a.operation=='prepare':task.prepare(a.root,config)
        elif a.operation=='check':
            from visuotactile.vitac_acceptance import comprehensive
            comprehensive(a.root)
        elif a.operation=='profile':task.profile(a.root,config)
        else:
            if a.session_root is None:p.error('Explicit finite --session-root is required')
            task.train(a.root,config,a.session_root,resume=a.resume)
    elif a.operation=='register':
        from visuotactile.vitac_evaluation import register
        if a.plan is None:p.error('--plan registration configuration required')
        register(a.root,a.plan)
    elif a.operation=='expert-worker':
        from visuotactile.vitac_evaluation import expert_worker
        expert_worker(a.root)
    elif a.operation=='evaluate':
        from visuotactile.vitac_evaluation import run
        run(a.root,a.plan)
    elif (a.root/'study_registration.json').exists():
        from visuotactile.vitac_retreat_analysis import report
        report(a.root)
    else:
        from visuotactile.vitac_report import report, report_readout
        (report_readout if (a.root/'common_initialization.json').exists() else report)(a.root)

if __name__=='__main__':main()
