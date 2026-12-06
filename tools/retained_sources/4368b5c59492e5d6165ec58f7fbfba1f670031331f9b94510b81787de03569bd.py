"""Small read-only lifecycle snapshot; never reads scientific outcomes."""
from pathlib import Path
import json
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]/'outputs/visuotactile/run/tight_paired_dagger_20261122_01'


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def snapshot():
    driver = HERE/'driver_eval_recovery12'
    test = ROOT/'evaluation/test'
    state = read(driver/'status.json')
    stage = read(test/'project_status.json')
    index = stage.get('stage')
    row = dict(utc=time.time(), driver_stage=state.get('stage'),
               failed=(driver/'failure.json').exists(), closed=(driver/'closure.json').exists(),
               test_terminal_waves=len(list(test.glob('wave*/results.json'))),
               wave=index, capacity_paused=read(HERE/'watch_shared_capacity12/resource_watch_v4_status.json').get('paused'))
    if type(index) is int:
        wave = test/f'wave{index:02d}'
        row.update(initialized=(wave/'initialization.json').exists(),
                   tick=read(wave/'batch_progress.json').get('tick'))
        boot = read(wave/'environment_initialization.json')
        if boot:
            row['startup_stage'] = boot.get('current_stage')
            if not row['initialized']:
                row['startup_seconds'] = round(time.time()-boot['events'][0]['utc'])
    return row


if __name__ == '__main__':
    print(json.dumps(snapshot(), ensure_ascii=False))
