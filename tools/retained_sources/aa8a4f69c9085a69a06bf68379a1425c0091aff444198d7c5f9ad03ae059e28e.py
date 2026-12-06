"""Finite CPU-only final evidence extraction and natural watcher closure.

Wait for the exact existing main service to finish. No simulation, training,
retries, policy changes, service signals, Git actions or scientific publication.
The final report remains a draft for root review.
"""
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
ROOT = PROJECT/'outputs/visuotactile/run/tight_paired_dagger_20261122_01'
OUT = HERE/'finish_after_main_recovery05_actual01'
WATCH = HERE/'watch_service_recovery05'
MAIN_SERVICES = ('tight-paired-main-recovery05.service', 'tight-paired-collection-recovery05.service')


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def write(path, value):
    from visuotactile.training_resources import atomic_json
    atomic_json(path, value)


def service_state(name):
    command = ['systemctl', '--user', 'show', name, '-p', 'ActiveState', '-p', 'SubState',
        '-p', 'MainPID', '-p', 'ControlGroup', '-p', 'Result', '-p', 'ExecMainStatus']
    result = subprocess.run(command, capture_output=True, text=True, timeout=5, check=True)
    return dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)


def service_closed(row):
    return row.get('ActiveState') == 'inactive' and row.get('SubState') == 'dead' and row.get('MainPID') == '0'


def cgroup_empty(row):
    value = row.get('ControlGroup')
    if not value:
        return True
    path = Path('/sys/fs/cgroup')/value.lstrip('/')
    return not path.exists() or all(not p.read_text().strip() for p in path.rglob('cgroup.procs'))


def main_receipts_closed(root=ROOT, audit=HERE):
    for directory in (audit/'driver_collection_recovery05', audit/'driver_main_recovery05', audit/'wait_main_recovery05'):
        require(not (directory/'failure.json').exists(), 'Existing execution failed: '+str(directory))
    statuses = ((audit/'driver_collection_recovery05/status.json', 'collection_suffix_closed'),
        (audit/'driver_main_recovery05/status.json', 'main_stages_complete'),
        (audit/'wait_main_recovery05/status.json', 'reviewed_main_closed'))
    for path, stage in statuses:
        if not path.exists() or read(path).get('stage') != stage:
            return False
    require(read(audit/'wait_main_recovery05/reviewed_main_exit.json')['returncode'] == 0,
        'Reviewed main did not exit successfully')
    for owner in (root/'owners/collection_recovery05', root/'owners/main_cache',
                  root/'owners/main_train', root/'evaluation/development', root/'evaluation/test'):
        require(not (owner/'project_failure.json').exists(), 'Owner failed: '+str(owner))
        require(read(owner/'project_exit.json').get('children_reaped') is True,
            'Owner descendants were not reaped: '+str(owner))
        require((owner/'project_complete.json').exists(), 'Owner completion missing: '+str(owner))
    for stage in ('summarize_development', 'summarize_test', 'audit_collection_cuda_noise_recovery05'):
        require(read(root/'cycle_logs'/(stage+'_exit.json'))['returncode'] == 0,
            'Final standalone audit did not succeed: '+stage)
    return True


def verify_watch_bytes(watch=WATCH, expected_pid=None):
    exit = read(watch/'resource_watch_v4_exit.json')
    require(expected_pid is None or exit.get('pid') == expected_pid, 'Closed watcher PID differs from registered live watcher')
    require(exit.get('conflicts') == [] and exit.get('modified_schedules') == 0
        and exit.get('exact_original_byte_restoration') is True, 'Watcher restoration has conflicts')
    backups = list(watch.glob('resource_watch_v4_backups_*_'+str(exit['pid'])))
    require(len(backups) == 1, 'Exact current watcher backup directory missing')
    checked = []
    for path in sorted(backups[0].glob('*.json')):
        row = read(path); target = Path(row['path'])
        require(not target.is_symlink(), 'A restored schedule became a symlink')
        if row['existed']:
            raw = base64.b64decode(row['base64'], validate=True)
            require(hashlib.sha256(raw).hexdigest() == row['sha256'] and target.read_bytes() == raw,
                'Restored schedule differs from original bytes: '+str(target))
        else:
            require(not target.exists(), 'Originally absent schedule remains: '+str(target))
        checked.append(str(target))
    require(checked, 'Watcher backup set must not be empty')
    return dict(watcher_pid=exit['pid'], exact_original_bytes=True, backup_paths_verified=len(checked), paths=checked)


def own_processes():
    import psutil
    found = []; errors = []
    prefixes = (str(ROOT), str(HERE))
    for proc in psutil.process_iter(['pid', 'create_time', 'cmdline']):
        if proc.pid == os.getpid():
            continue
        try:
            args = proc.info['cmdline'] or []
            if any(isinstance(v, str) and (any(v == p or v.startswith(p+'/') for p in prefixes)
                    or v.startswith('outputs.diagnostics.tight_paired_dagger_20261122_01.')) for v in args):
                found.append(dict(pid=proc.pid, created=proc.info['create_time'], command=args))
        except psutil.NoSuchProcess:
            continue
        except psutil.Error as exc:
            errors.append(dict(pid=proc.pid, error=repr(exc)))
    return dict(remaining=found, scan_uncertainty=errors)


class Finish:
    def __init__(self):
        self.deadline = read(ROOT/'session.json')['deadline']

    def finite(self):
        require(time.time() < self.deadline and not (ROOT/'STOP_CYCLE').exists(), 'Original finite session ended')

    def note(self, stage, **extra):
        write(OUT/'status.json', dict(stage=stage, utc=time.time(), pid=os.getpid(), **extra))

    def run(self, name, script, args):
        self.finite()
        from driver_support_v4 import wait_external, run_owned
        wait_external(self.deadline, ROOT/'STOP_CYCLE', lambda row:self.note('waiting_external_before_'+name, scan=row))
        self.note(name)
        command = ['taskset', '-c', '8-9', sys.executable, str(HERE/script), *args]
        with (OUT/(name+'.log')).open('x') as stream:
            rc = run_owned(command, stream, self.deadline, ROOT/'STOP_CYCLE')
        write(OUT/(name+'_exit.json'), dict(returncode=rc, command=command, utc=time.time()))
        require(rc == 0, 'CPU final evidence stage failed: '+name)

    def main(self):
        OUT.mkdir(exist_ok=False)
        scripts = ('finish_after_main_recovery05.py', 'extract_selected_ledgers_recovery05.py',
            'final_report_assembler.py', 'refresh_compute_record_recovery05.py', 'export_final_evidence_recovery05.py')
        identity = {str(HERE/name):digest(HERE/name) for name in scripts}
        watcher = read(WATCH/'resource_watch_v4_status.json')
        watcher_service = service_state('tight-paired-watch-recovery05.service')
        require(watcher_service['MainPID'] == str(watcher['pid']) and watcher_service['ActiveState'] == 'active',
            'Current live watcher service identity differs')
        write(OUT/'registration.json', dict(utc=time.time(), deadline=self.deadline, source_sha256=identity,
            watcher_identity=dict(pid=watcher['pid'], observed_utc=watcher['utc'], service=watcher_service),
            scope='Wait for exact existing complete main; CPU evidence extraction; natural watcher closure; draft only'))
        while True:
            self.finite()
            require(all(digest(path) == value for path, value in identity.items()), 'Registered finalization source changed')
            if main_receipts_closed():
                states = {name:service_state(name) for name in MAIN_SERVICES}
                if all(service_closed(v) for v in states.values()):
                    require(all(v['Result'] == 'success' and v['ExecMainStatus'] == '0' and cgroup_empty(v)
                        for v in states.values()), 'Main/collection service failed or left descendants')
                    break
            self.note('waiting_exact_main_natural_closure'); time.sleep(30)
        write(OUT/'main_services_closed.json', dict(utc=time.time(), services=states))
        ledgers = HERE/'selected_ledgers_final_actual01'
        assembly = HERE/'report_assembly_final_actual01'
        self.run('selected_ledgers', 'extract_selected_ledgers_recovery05.py', ['--output', str(ledgers)])
        require(read(ledgers/'extraction_status.json')['status'] == 'passed', 'Selected ledger extraction failed')
        self.run('report_assembly', 'final_report_assembler.py', ['--output', str(assembly)])
        require(read(assembly/'assembly_status.json')['status'] == 'draft_ready_for_root_review', 'Final draft gate failed')
        self.run('compute_accounting', 'refresh_compute_record_recovery05.py', [])
        self.run('export_dry_inventory', 'export_final_evidence_recovery05.py',
            ['--assembly', str(assembly), '--selected-ledgers', str(ledgers)])
        require(read(OUT/'export_dry_inventory.log').get('status') == 'dry_inventory_ready',
            'Final lightweight evidence inventory is still blocked')
        # No further own GPU stages exist. Leave archival work to its finite
        # natural completion; never signal it or another service.
        archive_services = ('tight-paired-cold-archive-capacity01.service',
                            'tight-paired-cold-archive-capacity02.service')
        while True:
            self.finite()
            archives = {name:service_state(name) for name in archive_services}
            if all(state['ActiveState'] in ('inactive', 'failed') and cgroup_empty(state)
                   for state in archives.values()):
                write(OUT/'archive_service_closed.json', dict(utc=time.time(), services=archives))
                break
            self.note('waiting_cold_archive_natural_closure'); time.sleep(5)
        sentinel = ROOT/'STOP_RESOURCE_WATCH'
        self.note('requesting_watcher_natural_exit')
        with sentinel.open('x') as stream:
            stream.write('All registered main GPU stages and CPU final extraction completed.\n')
        while True:
            self.finite()
            watch = service_state('tight-paired-watch-recovery05.service')
            if service_closed(watch):
                require(watch['Result'] == 'success' and watch['ExecMainStatus'] == '0' and cgroup_empty(watch),
                    'Watcher service failed or retained descendants')
                break
            time.sleep(1)
        restored = verify_watch_bytes(expected_pid=watcher['pid'])
        scan = own_processes()
        require(not scan['remaining'] and not scan['scan_uncertainty'], 'Own process closure could not be verified')
        write(OUT/'closure.json', dict(utc=time.time(), main_services=states, watcher_service=watch,
            schedule_restoration=restored, process_scan=scan, excluded_self_pid=os.getpid(),
            self_service_must_be_checked_after_exit=True,
            historical_limitations='Original interrupted collection has no exit receipt; old watcher had two conflicts. Those historical records remain unchanged.'))
        self.note('draft_ready_and_owned_work_closed', report=str(assembly), ledgers=str(ledgers),
            root_scientific_review_required=True, lightweight_export_not_applied=True)


def main():
    os.environ.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
    finish = Finish()
    try:
        finish.main()
    except BaseException as exc:
        if OUT.exists():
            write(OUT/'failure.json', dict(utc=time.time(), error=repr(exc), traceback=traceback.format_exc()))
            finish.note('stopped_with_evidence', error=repr(exc))
        raise


if __name__ == '__main__':
    main()
