"""Read only bounded metadata for compact active-run monitoring; no outcomes."""
import json
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2] / 'outputs/visuotactile/run/tight_paired_dagger_20261122_01'


def read(path):
    try:
        if path.stat().st_size > 2 ** 20:
            raise ValueError('Large metadata refused: ' + str(path))
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}


def snapshot():
    status = read(HERE / 'driver_backend_recovery10/status.json')
    watch = read(HERE / 'watch_shared_capacity10/resource_watch_v4_status.json')
    out = dict(utc=round(time.time()), stage=status.get('stage'),
               failure=read(HERE / 'driver_backend_recovery10/failure.json'),
               closed=(HERE / 'driver_backend_recovery10/closure.json').exists(),
               paused=watch.get('paused'), reason=watch.get('reason'))
    for role in 'AB':
        progress = read(ROOT / f'learning/{role}/backend/{role}/training/progress.json')
        out[role] = {key: progress[key] for key in ('epoch', 'update', 'utc') if key in progress}
    out['evaluation'] = {cohort: len(list((ROOT / 'evaluation' / cohort).glob('wave*/results.json')))
                         for cohort in ('development', 'test')}
    return out


if __name__ == '__main__':
    print(json.dumps(snapshot()))
