"""Read-only progress counts. Never opens a policy outcome or tensor payload."""
from pathlib import Path
import json
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2] / 'outputs/visuotactile/run/tight_paired_dagger_20261122_01'


def small(path):
    if path.stat().st_size > 2**20:
        raise ValueError('Oversize progress metadata')
    return json.loads(path.read_text())


def snapshot():
    out = {'utc': round(time.time())}
    for cohort, registered in (('development', 8), ('test', 64)):
        evaluation = ROOT / 'evaluation' / cohort
        started = sorted(evaluation.glob('wave*/run_started.json'))
        row = dict(registered=registered, launched=len(started),
                   closed=len(list(evaluation.glob('wave*/results.json'))),
                   owner_failed=(evaluation/'project_failure.json').exists(),
                   owner_complete=(evaluation/'project_complete.json').exists())
        if started:
            wave = started[-1].parent
            row['wave'] = wave.name
            if not (wave/'initialization.json').exists():
                row['startup_elapsed_s'] = round(time.time() - small(started[-1])['utc'])
            for filename, keys in (
                ('batch_progress.json', ('tick', 'active_count', 'closed_results')),
                ('initialization.json', ('seconds',)),
            ):
                path = wave / filename
                if path.exists():
                    progress = small(path)
                    row.update({key: progress[key] for key in keys if key in progress})
        out[cohort] = row
    out['driver_failed'] = (HERE/'driver_backend_recovery10/failure.json').exists()
    out['driver_closed'] = (HERE/'driver_backend_recovery10/closure.json').exists()
    watcher = small(HERE/'watch_shared_capacity10/resource_watch_v4_status.json')
    out['paused'] = watcher['paused']
    out['reason'] = watcher['reason']
    return out


if __name__ == '__main__':
    print(json.dumps(snapshot()))
