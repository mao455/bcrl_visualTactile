"""Frozen07 archive semantics, with a capacity wait before each transaction.

The existing Control.check implements bounded pressure waiting and STOP/deadline.
Running it before the first direct safety call avoids attempting a transaction
while that capacity checker already refuses. All original safety calls remain.
"""
import hashlib
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
FROZEN = HERE / 'leased_archive_shared07.py'
FROZEN_SHA = '4cec7f3172a4e810260e7cd08af605b31540284e8c5ba37ab3e42da56f12456d'


def gate_archive(original):
    def archive(row, binding, control, safety, **kwargs):
        control.check()
        return original(row, binding, control, safety, **kwargs)
    return archive


def main():
    if hashlib.sha256(FROZEN.read_bytes()).hexdigest() != FROZEN_SHA:
        raise ValueError('Frozen shared07 resource adapter differs')
    spec = importlib.util.spec_from_file_location('shared09_frozen_shared07', FROZEN)
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    adapter.LOG = HERE / 'archive_shared09_capacity.jsonl'
    adapter.leased.archive = gate_archive(adapter.leased.archive)
    adapter.main()


if __name__ == '__main__':
    main()
