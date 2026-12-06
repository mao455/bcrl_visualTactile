"""Sequential bounded viewing supervisor, continuously measuring whole-card load."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path.cwd()))
from visuotactile.collection_resources import Supervisor
root = Path(__file__).resolve().parent
tasks = ['tight_insertion', 'beam_assembly_step1', 'beam_assembly_step2', 'screwing']

class ScreenshotSupervisor(Supervisor):
    def sample(self):
        row = super().sample()
        memory = {line.split(':')[0]: int(line.split()[1])*1024
                  for line in Path('/proc/meminfo').read_text().splitlines()}
        if memory['MemAvailable'] < 10*1024**3:
            self.stop_reason = 'RAM reserve below 10 GiB'
        free = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free',
            '--format=csv,noheader,nounits'], text=True, timeout=3)
        if float(free.splitlines()[0]) < 4096:
            self.stop_reason = 'VRAM reserve below 4 GiB'
        return row

deadline = json.loads((root/'monitor'/'resources.json').read_text())['deadline_epoch']
sup = ScreenshotSupervisor(root / 'monitor_recovery', deadline,
    disk_reserve_bytes=12_000_000_000, average_only=True)
results = []
try:
    for task in tasks:
        while not (Path('pretrained_assembly') / task / 'model.pth').is_file():
            sup.wait(1)
        print('START ' + task, flush=True)
        destination = root / task
        log = root / (task+'.log')
        if destination.exists():
            destination = root / (task+'_attempt2')
            log = root / (task+'_attempt2.log')
        code = sup.run(['bash', 'visuotactile/run_cpu.sh', str(root/'capture_task.py'),
            '--problem', task, '--output', str(destination)], log, timeout=600)
        results.append(dict(problem=task, exit_code=code))
        (root/'status.json').write_text(json.dumps(dict(state='running', results=results), indent=2))
        if code != 0:
            raise RuntimeError('Viewing process failed: '+task)
        if destination.name != task:
            (root/(task+'_successful_attempt.json')).write_text(json.dumps(dict(path=str(destination))))
        print('DONE ' + task, flush=True)
    (root/'status.json').write_text(json.dumps(dict(state='complete', results=results,
        resources=sup.latest), indent=2))
except BaseException as error:
    (root/'status.json').write_text(json.dumps(dict(state='blocked', error=repr(error),
        results=results, resources=sup.latest), indent=2))
    raise
