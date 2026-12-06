"""Bounded read-only host sampling of the verified current B frontend."""
import argparse
import json
from pathlib import Path
import time

import psutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    audit = Path(__file__).resolve().parent
    output = args.output.resolve()
    assert output.parent == audit and not output.exists()
    pid = 2555389
    proc = psutil.Process(pid)
    command = proc.cmdline()
    assert command[1:4] == ['-m', 'tools.tight_paired_learning', 'frontend']
    assert command[-2:] == ['--role', 'B']
    create_time = proc.create_time()
    rows = []
    for i in range(31):
        assert proc.create_time() == create_time
        base = Path('/proc') / str(pid)
        raw = (base / 'stat').read_text()
        fields = raw[raw.rindex(')') + 2:].split()
        sched = [list(map(int, x.read_text().split())) for x in (base / 'task').glob('*/schedstat')]
        rows.append(dict(utc=time.time(), state=fields[0], minflt=int(fields[7]),
            majflt=int(fields[9]), delayacct_blkio_ticks=int(fields[39]),
            wchan=(base / 'wchan').read_text().strip(), cpu=list(proc.cpu_times()),
            io=proc.io_counters()._asdict(), rss=proc.memory_info().rss,
            sched_runtime_ns=sum(x[0] for x in sched),
            sched_queued_ns=sum(x[1] for x in sched),
            io_psi=Path('/proc/pressure/io').read_text().strip(),
            memory_psi=Path('/proc/pressure/memory').read_text().strip(),
            diskstats_nvme=Path('/sys/block/nvme0n1/stat').read_text().strip()))
        if i < 30:
            time.sleep(1)
    a, b = rows[0], rows[-1]
    summary = dict(duration_s=b['utc']-a['utc'],
        cpu_runtime_s=(b['sched_runtime_ns']-a['sched_runtime_ns'])/1e9,
        cpu_queue_wait_s=(b['sched_queued_ns']-a['sched_queued_ns'])/1e9,
        read_bytes=b['io']['read_bytes']-a['io']['read_bytes'],
        states={s: sum(r['state'] == s for r in rows) for s in {r['state'] for r in rows}},
        wchan=sorted({r['wchan'] for r in rows}))
    with output.open('x') as stream:
        json.dump(dict(status='read_only_sampled', pid=pid, create_time=create_time,
            command=command, affinity=proc.cpu_affinity(), rows=rows, summary=summary,
            no_runtime_changes_or_GPU_work=True), stream, indent=2)
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
