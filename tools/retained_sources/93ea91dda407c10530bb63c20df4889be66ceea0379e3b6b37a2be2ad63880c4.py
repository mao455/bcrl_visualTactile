"""Small read-only progress snapshot; no payloads, signals or runtime writes."""
import json
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]/'outputs/visuotactile/run/tight_paired_dagger_20261122_01'


def read(path):
    if not path.exists():
        return None
    if path.stat().st_size > 8*2**20:
        raise ValueError('Large receipt refused: '+str(path))
    return json.loads(path.read_text())


def snapshot():
    now = time.time()
    main = read(HERE/'driver_backend_recovery07/status.json') or {}
    watch = read(HERE/'watch_shared_capacity07/resource_watch_v4_status.json') or {}
    measured = (watch.get('capacity') or {}).get('observed') or {}
    out = dict(utc=now, stage=main.get('stage'),
        main_failure=read(HERE/'driver_backend_recovery07/failure.json'),
        closed=(HERE/'driver_backend_recovery07/closure.json').exists(),
        paused=watch.get('paused'), reason=watch.get('reason'),
        watcher_age_s=round(now-watch.get('utc',now),1),
        gpu_free_mib=measured.get('gpu_free_mib'),
        ram_available_gib=round(measured.get('ram_available_bytes',0)/2**30,1),
        disk_free_gib=round(measured.get('disk_free_bytes',0)/2**30,1),
        watch_errors=watch.get('errors'), components={}, nominal={}, evaluation={})
    for role in 'AB':
        nominal=ROOT/'learning'/role/'backend'/role/'nominal'
        data=read(ROOT/'learning'/role/'state_data/data.json') or {}
        expected=sum(len(data.get('splits',{}).get(k,[])) for k in ('train','validation'))
        out['nominal'][role] = dict(episodes=len(list(nominal.glob('*.pt'))), expected=expected,
            complete=(nominal.parent.parent/'cache_complete.json').exists())
        for name, sub in [('DP','training'),('rear',f'backend/{role}/training')]:
            directory=ROOT/'learning'/role/sub
            row=read(directory/'progress.json') or {}
            out['components'][role+'_'+name]={k:row[k] for k in ('epoch','control_tick_epoch','updates','utc') if k in row}
            deploy=read(directory/'deployment.json')
            if deploy:out['components'][role+'_'+name]['deployed']=dict(epoch=deploy['epoch'],updates=deploy['update'])
    for cohort in ('development','test'):
        directory=ROOT/'evaluation'/cohort
        reg=read(directory/'registration.json')
        if reg:
            rows=[read(path) for path in directory.glob('wave*/results.json')]
            out['evaluation'][cohort]=dict(expected=4*reg['n'],
                completed_rows=sum(len(row) for row in rows if isinstance(row,list)),
                summarized=(directory/'summary/primary_summary.json').exists())
    return out


if __name__=='__main__':
    print(json.dumps(snapshot(),ensure_ascii=False))
