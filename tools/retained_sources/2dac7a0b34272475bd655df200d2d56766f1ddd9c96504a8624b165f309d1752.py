"""Adopt the same Kit worker; remove only the optional 40% resume hysteresis."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
sys.path.insert(0, str(Path.cwd()))
from visuotactile.collection_resources import Supervisor
root = Path(__file__).resolve().parent
old_parent, first_pid = 3205013, 3205025
assert 'run_capture.py' in Path(f'/proc/{old_parent}/cmdline').read_text()
assert str(root/'capture_task.py') in Path(f'/proc/{first_pid}/cmdline').read_text()
assert os.getpgid(first_pid) == first_pid
previous = json.loads((root/'monitor_recovery/resources.json').read_text())
deadline = previous['deadline_epoch']
# Kill only our scheduler, preserving its already-started worker and all logs.
os.kill(old_parent, signal.SIGKILL)
sup = Supervisor(root/'monitor_continued', deadline, disk_reserve_bytes=12_000_000_000, average_only=True)
# Carry all earlier measured intervals of the adopted attempt into the new guard.
saved = [json.loads(x) for x in (root/'monitor_recovery/gpu_samples.jsonl').read_text().splitlines()]
now_mono, now_utc = time.monotonic(), time.time()
sup.samples = [(now_mono-(now_utc-r['utc_epoch']), r['whole_card_percent']) for r in saved]
sup.started = sup.samples[0][0]
sup.paused_s = previous['wall_throttled_s']
results = []
active_pid = first_pid

def alive(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().split(') ')[1].split()[0] != 'Z'
    except FileNotFoundError:
        return False

def safe(row):
    mem = {line.split(':')[0]: int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()}
    free = float(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'], text=True, timeout=3).splitlines()[0])
    if mem['MemAvailable'] < 10*1024**3 or free < 4096:
        return False
    return row['whole_card_percent'] is not None and row['whole_card_batch_percent'] <= 45 and (row['whole_card_rolling_60s_percent'] or 0) <= 45

try:
    for ordinal, task in enumerate(['tight_insertion','beam_assembly_step1','beam_assembly_step2','screwing']):
        directory = root / (task+'_attempt2' if ordinal == 0 else task)
        log_handle = None
        child = None
        paused = ordinal == 0
        began = time.monotonic()
        if ordinal:
            while not safe(sup.sample()):
                sup.check(); time.sleep(1)
            log_handle = (root/(task+'.log')).open('x')
            child = subprocess.Popen(['bash','visuotactile/run_cpu.sh',str(root/'capture_task.py'),
                '--problem',task,'--output',str(directory)], stdout=log_handle,
                stderr=subprocess.STDOUT, start_new_session=True)
            active_pid = child.pid
        print('RUN '+task+' pid='+str(active_pid), flush=True)
        while alive(active_pid):
            row = sup.sample(); sup.check()
            if time.monotonic()-began > 600:
                raise TimeoutError('Viewing worker wall limit')
            should_pause = not safe(row)
            if should_pause != paused and alive(active_pid):
                os.killpg(active_pid, signal.SIGSTOP if should_pause else signal.SIGCONT)
                paused = should_pause
            if paused:
                sup.paused_s += 1
            time.sleep(1)
        code = child.wait() if child else None
        active_pid = None
        if log_handle:
            log_handle.close()
        result = directory/'result.json'
        if not result.is_file() or (code is not None and code != 0):
            raise RuntimeError('No completed screenshot: '+task+' exit='+str(code))
        if ordinal == 0:
            (root/(task+'_successful_attempt.json')).write_text(json.dumps(dict(path=str(directory))))
        results.append(dict(problem=task, path=str(directory), exit_code=code, owned_worker_exited=True))
        (root/'status.json').write_text(json.dumps(dict(state='running', results=results), indent=2))
        print('DONE '+task, flush=True)
    sup.sample()
    (root/'status.json').write_text(json.dumps(dict(state='complete', results=results, resources=sup.latest), indent=2))
finally:
    if active_pid and alive(active_pid):
        os.killpg(active_pid, signal.SIGCONT)
        os.killpg(active_pid, signal.SIGTERM)
        end = time.monotonic()+5
        while alive(active_pid) and time.monotonic()<end:
            time.sleep(.2)
        if alive(active_pid):
            os.killpg(active_pid, signal.SIGKILL)
