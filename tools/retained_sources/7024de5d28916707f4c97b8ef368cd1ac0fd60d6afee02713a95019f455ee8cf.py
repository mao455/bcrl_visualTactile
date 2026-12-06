"""Read only small recovery10 receipts; no scientific data or outcome details."""
import json
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2] / 'outputs/visuotactile/run/tight_paired_dagger_20261122_01'


def read(path):
    try:
        if path.stat().st_size > 8 * 2**20:
            raise ValueError('Large progress receipt refused: ' + str(path))
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None


def snapshot():
    now = time.time()
    status = read(HERE / 'driver_backend_recovery10/status.json') or {}
    watch = read(HERE / 'watch_shared_capacity10/resource_watch_v4_status.json') or {}
    out = dict(utc=now, stage=status.get('stage'),
               failure=read(HERE / 'driver_backend_recovery10/failure.json'),
               closed=(HERE / 'driver_backend_recovery10/closure.json').exists(),
               paused=watch.get('paused'), reason=watch.get('reason'),
               watcher_age_s=round(now-watch.get('utc', now), 1), components={})
    for role in 'AB':
        base = ROOT / 'learning' / role
        index = read(base / f'backend/{role}/nominal/index.json') or {}
        out['components'][role+'_cache'] = len(index.get('episodes', {}))
        for component, sub in [('DP', 'training'), ('rear', f'backend/{role}/training')]:
            directory = base / sub
            progress = read(directory / 'progress.json') or {}
            if progress:
                out['components'][role+'_'+component] = {
                    k: progress[k] for k in ('epoch', 'control_tick_epoch', 'updates', 'utc') if k in progress}
            deployment = read(directory / 'deployment.json') or {}
            if deployment:
                out['components'][role+'_'+component+'_deployed'] = {
                    k: deployment[k] for k in ('epoch', 'update') if k in deployment}
    out['evaluation'] = {}
    for cohort in ('development', 'test'):
        directory = ROOT / 'evaluation' / cohort
        registration = read(directory / 'registration.json')
        if registration:
            rows = [read(p) for p in directory.glob('wave*/results.json')]
            out['evaluation'][cohort] = dict(expected=4*registration['n'],
                result_rows=sum(len(row) for row in rows if isinstance(row, list)),
                summarized=(directory / 'summary/primary_summary.json').exists())
    return out


if __name__ == '__main__':
    print(json.dumps(snapshot(), ensure_ascii=False))
