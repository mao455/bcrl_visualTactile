"""Read-only lifecycle progress. Scientific results are never interpreted."""
from pathlib import Path
import json
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]/'outputs/visuotactile/run/tight_paired_dagger_20261122_01'


def read(path):
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return {}


def snapshot():
    driver = HERE/'driver_test_admission14'
    owner = ROOT/'owners/test_fragment13'
    test = ROOT/'evaluation/test'
    registration = read(HERE/'TEST_ADMISSION14_REGISTRATION.json')
    stage = read(owner/'project_status.json')
    number = stage.get('stage')
    indices = registration.get('eligible_indices', [])
    wave = indices[number] if type(number) is int and 0 <= number < len(indices) else None
    row = dict(utc=time.time(), driver_stage=read(driver/'status.json').get('stage'),
               failed=(driver/'failure.json').exists(), closed=(driver/'closure.json').exists(),
               dispatched_suffix_waves=len(list((owner/'dispatches').glob('wave*.json'))),
               terminal_test_waves=len(list(test.glob('wave*/process_exit_requested.json'))),
               original_wave=wave,
               capacity_paused=read(HERE/'watch_shared_capacity14/resource_watch_v4_status.json').get('paused'))
    if wave is not None:
        directory = test/f'wave{wave:02d}'
        row.update(initialized=(directory/'initialization.json').exists(),
                   tick=read(directory/'batch_progress.json').get('tick'))
        boot = read(directory/'environment_initialization.json')
        if boot:
            row['startup_stage'] = boot.get('current_stage')
            if not row['initialized'] and boot.get('events'):
                row['startup_seconds'] = round(time.time()-boot['events'][0]['utc'])
    return row


if __name__ == '__main__':
    print(json.dumps(snapshot(), ensure_ascii=False))
