"""Resource-only cold-archive adapter: 32MiB/s accounted I/O, idle priority.

The frozen exclusive leases, complete decoded/source hashes, protected inventory,
durable no-overwrite receipts and capacity stop are delegated unchanged.
External presence is recorded; actual RAM/disk/I/O pressure governs coexistence.
"""
import hashlib
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import leased_numeric_archive as leased
from resource_watch_v4 import external_test_processes

LEASE_SHA = '1da5cc0d131af62d1c559ff8a975ad6655689834f1936e8fddde3a1502311a06'
CAP = 32 << 20
LOG = HERE/'archive_shared07_capacity.jsonl'
ORIGINAL_CONTROL = leased.Control


def observed():
    scan = leased.base.bounded_inspection(external_test_processes)
    if (not isinstance(scan, dict) or not isinstance(scan.get('processes'), list)
            or scan.get('errors') != []):
        raise ValueError('Unknown external process inspection')
    lines = Path('/proc/pressure/io').read_text().splitlines()
    full = next(line for line in lines if line.startswith('full '))
    pressure = float(dict(item.split('=') for item in full.split()[1:])['avg10'])
    if not 0 <= pressure <= 100:
        raise ValueError('Invalid I/O pressure')
    return dict(utc=time.time(), external_scan=scan, io_full_avg10_percent=pressure,
        ram_available_bytes=leased.base.psutil.virtual_memory().available,
        disk_free_bytes=leased.base.psutil.disk_usage(leased.base.ROOT).free)


def allowed(row):
    return (row['ram_available_bytes'] >= 12*2**30
        and row['disk_free_bytes'] >= 12*2**30
        and row['io_full_avg10_percent'] <= 5.)


class CapacityWait(RuntimeError):
    pass


class Control(ORIGINAL_CONTROL):
    def __init__(self, deadline, stop, **kwargs):
        super().__init__(deadline, stop, **kwargs)
        self.rate = CAP

    def check(self):
        while True:
            try:
                return super().check()
            except CapacityWait:
                if time.time() >= self.deadline or self.stop.exists():
                    raise TimeoutError("Archive deadline/STOP during capacity wait")
                # Reinvoke the leased checker on every bounded iteration so a
                # new opener aborts immediately; only measured pressure waits.
                time.sleep(.2)


def checker_factory(_watcher):
    def check():
        while True:
            row = observed()
            row['allowed'] = allowed(row)
            with LOG.open('a') as stream:
                stream.write(json.dumps(row)+'\n')
            if row['allowed']:
                return
            raise CapacityWait("Cold archive yields to measured pressure/capacity; preserve current transaction")
    return check


def main():
    actual = hashlib.sha256(Path(leased.__file__).read_bytes()).hexdigest()
    if actual != LEASE_SHA:
        raise ValueError('Frozen exclusive-lease implementation differs')
    leased.Control = Control
    leased.base.make_external_checker = checker_factory
    leased.main()


if __name__ == '__main__':
    main()
