"""Advance the already reserved development comparison after complete audits."""
import json, os, subprocess, sys, time
from pathlib import Path
from tools.ab_next_stage import ROOT, PROJECT, read
from visuotactile.training_resources import atomic_json

receipt = ROOT / 'recurrent_to_fresh16_transition01.json'
assert not receipt.exists()
record = dict(pid=os.getpid(), started_utc=time.time(), phase='await_closed_recurrent32',
              final_test_opened=False, fresh_development_unique_opportunities=64)
atomic_json(receipt, record)
try:
    while not all((ROOT / name).exists() for name in [
        'recurrent_local_r04_audit_v1/summary.json',
        'recurrent_local_r04_online_geometry_audit.json']):
        prior = read(ROOT / 'recurrent_local_r04_eval_transition01.json')
        if not Path(f"/proc/{prior['pid']}").exists():
            raise RuntimeError('Prior transition exited before required complete audits')
        assert time.time() < read(ROOT / 'session.json')['deadline'] - 7200
        time.sleep(2)
    assert read(ROOT / 'recurrent_local_r04_audit_v1/summary.json')['complete']
    for row in read(ROOT / 'recurrent_local_r04_eval_transition01.json')['attempts']:
        assert read(Path(row['root']) / 'project_exit.json')['children_reaped']
    for name in ['choose_candidates.py', 'prepare.py']:
        record.update(phase=name, utc=time.time()); atomic_json(receipt, record)
        subprocess.run([sys.executable, str(ROOT / 'staging/fresh_development16' / name)], check=True)
    record.update(phase='running_fresh16', utc=time.time()); atomic_json(receipt, record)
    subprocess.run([sys.executable, str(ROOT / 'staging/fresh_development16/run.py')], check=True)
    assert read(ROOT / 'fresh_development16_20261204_01/audit_v1/summary.json')['complete']
    record.update(phase='complete', complete=True, finished_utc=time.time())
except BaseException as error:
    record.update(phase='failed', complete=False, finished_utc=time.time(), error=repr(error))
    atomic_json(receipt, record)
    raise
atomic_json(receipt, record)
print(json.dumps(record), flush=True)
