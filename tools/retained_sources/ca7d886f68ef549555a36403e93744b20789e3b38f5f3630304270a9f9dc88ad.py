"""New finite session identity; frozen shared07 behavior, separate capacity log."""
import hashlib
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
FROZEN = HERE / 'leased_archive_shared07.py'
FROZEN_SHA = '4cec7f3172a4e810260e7cd08af605b31540284e8c5ba37ab3e42da56f12456d'


def main():
    if hashlib.sha256(FROZEN.read_bytes()).hexdigest() != FROZEN_SHA:
        raise ValueError('Frozen shared07 resource adapter differs')
    spec = importlib.util.spec_from_file_location('shared08_frozen_shared07', FROZEN)
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    adapter.LOG = HERE / 'archive_shared08_capacity.jsonl'
    adapter.main()


if __name__ == '__main__':
    main()
