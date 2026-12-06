"""Read small current receipts and print concise progress; no experiment writes."""
import json
import time
from pathlib import Path

AUDIT = Path(__file__).resolve().parent
ROOT = AUDIT.parents[2] / 'outputs/visuotactile/run/tight_paired_dagger_20261122_01'


def read(path):
    if not path.exists():
        return None
    if path.stat().st_size > 8 * 2**20:
        raise ValueError('Large receipt refused: ' + str(path))
    return json.loads(path.read_text())


def snapshot():
    now = time.time()
    main = read(AUDIT / 'driver_main_recovery05/status.json') or {}
    watch = read(AUDIT / 'watch_shared_capacity06/resource_watch_v4_status.json') or {}
    out = dict(utc=now, stage=main.get('stage'),
               main_failure=read(AUDIT / 'driver_main_recovery05/failure.json'),
               paused=watch.get('paused'), reason=watch.get('reason'),
               watcher_age_s=round(now - watch.get('utc', now), 1))
    out['components'] = {}
    for role in 'AB':
        for component, sub in [('DP', 'training'), ('rear', f'backend/{role}/training')]:
            path = ROOT / 'learning' / role / sub
            row = read(path / 'progress.json')
            if row:
                out['components'][role + '_' + component] = {
                    key: row[key] for key in ('epoch', 'control_tick_epoch', 'updates', 'batch_index', 'utc') if key in row}
            deployment = read(path / 'deployment.json')
            if deployment:
                out['components'][role + '_' + component + '_deployed'] = {
                    key: deployment[key] for key in ('epoch', 'update') if key in deployment}
    out['evaluation'] = {}
    for cohort in ('development', 'test'):
        directory = ROOT / 'evaluation' / cohort
        registration = read(directory / 'registration.json')
        if registration:
            results = [read(path) for path in directory.glob('wave*/results.json')]
            out['evaluation'][cohort] = dict(expected=4 * registration['n'],
                result_rows=sum(len(row) for row in results if isinstance(row, list)),
                summarized=(directory / 'summary/primary_summary.json').exists())
    return out


if __name__ == '__main__':
    print(json.dumps(snapshot(), ensure_ascii=False))
