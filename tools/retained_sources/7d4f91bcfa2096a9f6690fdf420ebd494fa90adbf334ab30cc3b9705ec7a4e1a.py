"""AUDIT-only byte-exact cold numeric.h5 archives. Dry-run unless --apply.

No torch/Kit imports. Build a reviewable allowlist first; no run launches itself.
The original is unlinked only after a verified adjacent archive and durable restore
manifest exist. Archived paths are absent, with an adjacent .archive.json restore
receipt; they are never replaced by a misleading text file named numeric.h5.
"""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import signal
import stat
import threading
import time

import psutil
import zstandard as zstd

AUDIT = Path(__file__).resolve().parent
PROJECT = AUDIT.parents[2]
ROOT = PROJECT/'outputs/visuotactile/run/tight_paired_dagger_20261122_01'
CHUNK = 1 << 20
RATE = 16 << 20
RESERVE = 12 << 30
VERSION = 'historical_numeric_byteexact_archive_v1'
INSPECTION_TIMEOUT = 2.0
EXTERNAL_INTERVAL = 1.0


class InspectionExpired(BaseException):
    """Bypass scanner OSError/Exception handlers, then fail closed at the boundary."""


def bounded_inspection(callback, *, timeout=INSPECTION_TIMEOUT):
    """Main-thread owned alarm only; never signals or terminates other processes."""
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError('Inspection requires the main thread')
    if not 0 < timeout <= INSPECTION_TIMEOUT:
        raise ValueError('Inspection timeout must be positive and <=2 seconds')
    if signal.getitimer(signal.ITIMER_REAL) != (0.0, 0.0):
        raise RuntimeError('Existing process alarm prevents isolated inspection')
    previous = signal.getsignal(signal.SIGALRM)
    def expired(signum, frame):
        raise InspectionExpired()
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, timeout)
    try:
        try:
            return callback()
        except InspectionExpired:
            raise TimeoutError('Safety inspection exceeded its finite timeout') from None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def read(path):
    return json.loads(Path(path).read_bytes())


def fsync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def durable_json(path, value):
    """Publish a new receipt without overwriting any existing evidence."""
    path = Path(path)
    temporary = path.with_name(path.name+'.partial-'+str(time.time_ns()))
    with temporary.open('xb') as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False).encode()+b'\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.link(temporary, path)  # no-overwrite atomic publication
    temporary.unlink()
    fsync_dir(path.parent)


def digest(path, control=None):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while True:
            if control:
                control.check()
            block = stream.read(CHUNK)
            if not block:
                break
            result.update(block)
            if control:
                control.account(len(block))
    return result.hexdigest()


def snapshot(path):
    value = Path(path).lstat()
    if not stat.S_ISREG(value.st_mode) or value.st_nlink != 1:
        raise ValueError('Single-link regular file required')
    return dict(dev=value.st_dev, inode=value.st_ino, bytes=value.st_size,
                mode=stat.S_IMODE(value.st_mode), mtime_ns=value.st_mtime_ns,
                ctime_ns=value.st_ctime_ns, nlink=value.st_nlink)


def eligible_path(path, *, project=PROJECT, root=ROOT):
    path = Path(path).absolute()
    run = project/'outputs/visuotactile/run'
    if (path.name != 'numeric.h5' or not path.is_relative_to(run)
            or path.is_relative_to(root) or path.resolve() != path
            or 'project_archive' in path.parts):
        raise ValueError('Only canonical closed historical run/numeric.h5 is eligible')
    # Original400 is outside run; never allow an alias into it via symlinks.
    return path


def collect_protected(root=ROOT, guard_manifests=()):
    protected = set()
    def protect_path(path):
        path = Path(path).resolve()
        protected.add(str(path))
        # The case numeric trace is part of a current source trajectory even
        # when its training entry names demonstration/data.h5 only.
        if path.parent.name == 'demonstration':
            protected.add(str(path.parent.parent/'numeric.h5'))
        elif path.suffix in ('.h5', '.hdf5'):
            protected.add(str(path.parent/'numeric.h5'))
    manifests = list(root.rglob('data.json')) + [root/'experts_shared/expert_entries.json']
    for manifest in manifests:
        if not manifest.exists():
            continue
        value = read(manifest)
        entries = value.get('entries', value if manifest.name == 'expert_entries.json' else {})
        for entry in entries.values():
            if isinstance(entry, dict) and isinstance(entry.get('path'), str):
                path = Path(entry['path'])
                protect_path(path if path.is_absolute() else manifest.parent/path)
    def paths(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if isinstance(key, str) and key.startswith('/'):
                    protect_path(key)
                if key in ('path', 'source', 'source_path') and isinstance(item, str) and item.startswith('/'):
                    protect_path(item)
                if isinstance(item, (dict, list)):
                    paths(item)
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, str) and item.startswith('/'):
                    protect_path(item)
                elif isinstance(item, (dict, list)):
                    paths(item)
    for path in guard_manifests:
        paths(read(path))
    return protected


def _live_references(path):
    """Same-user open files, mapped files and literal argv; uncertainty blocks."""
    path = str(Path(path).resolve())
    matches, errors = [], []
    for process in psutil.process_iter(['pid', 'uids']):
        if process.pid == os.getpid():
            continue
        try:
            if process.info['uids'].real != os.getuid():
                continue
            if process.status() == psutil.STATUS_ZOMBIE:
                continue
            opened = {str(Path(item.path).resolve()) for item in process.open_files()}
            # Avoid constructing/resolving every mapping in unrelated Python/
            # Kit processes. Kernel maps supply the underlying canonical path;
            # decode its documented octal escapes before a conservative match.
            mapped = False
            with open(f'/proc/{process.pid}/maps', 'rb') as maps:
                for line in maps:
                    fields = line.rstrip(b'\n').split(None, 5)
                    if len(fields) < 6:
                        continue
                    name = re.sub(rb'\\([0-7]{3})', lambda m: bytes([int(m[1], 8)]), fields[5])
                    if os.fsdecode(name) in (path, path+' (deleted)'):
                        mapped = True
                        break
            argv = process.cmdline()
            if path in opened or mapped or path in argv:
                matches.append(dict(pid=process.pid, argv=argv))
        except psutil.NoSuchProcess:
            continue
        except (psutil.Error, OSError) as error:
            errors.append(dict(pid=process.pid, error=repr(error)))
    if matches or errors:
        raise RuntimeError('Live reference or uncertain process inspection: '+json.dumps(dict(matches=matches, errors=errors)))


def live_references(path):
    return bounded_inspection(lambda: _live_references(path))


def make_external_checker(watcher):
    """Load once, check periodically without per-chunk helpers or module reloads."""
    def load():
        spec = importlib.util.spec_from_file_location('archive_external_watch', watcher)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    module = bounded_inspection(load)
    def quiet():
        value = bounded_inspection(module.external_test_processes)
        if value['processes'] or value['errors']:
            raise RuntimeError('External v4 detector is not quiet: '+json.dumps(value))
    return quiet


class Control:
    def __init__(self, deadline, stop, *, rate=RATE, external_check=None, interval=EXTERNAL_INTERVAL):
        if not math.isfinite(deadline) or deadline <= time.time() or not 0 < rate <= RATE:
            raise ValueError('Finite live deadline and <=16MiB/s rate required')
        if not 0 < interval <= EXTERNAL_INTERVAL:
            raise ValueError('External inspection interval must be positive and <=1 second')
        self.deadline, self.stop, self.rate = deadline, Path(stop), rate
        self.started, self.bytes = time.monotonic(), 0
        self.external_check, self.interval, self.next_external = external_check, interval, 0

    def check(self):
        if time.time() >= self.deadline or self.stop.exists():
            raise TimeoutError('Archive finite deadline or explicit STOP')
        if self.external_check and time.monotonic() >= self.next_external:
            self.external_check()
            self.next_external = time.monotonic()+self.interval
            if time.time() >= self.deadline or self.stop.exists():
                raise TimeoutError('Archive finite deadline or explicit STOP')

    def account(self, size):
        self.bytes += size
        while self.bytes/self.rate > time.monotonic()-self.started:
            self.check()
            time.sleep(min(.1, self.bytes/self.rate-(time.monotonic()-self.started)))
        self.check()


class CountedReader:
    def __init__(self, stream, control):
        self.stream, self.control = stream, control

    def read(self, size=-1):
        self.control.check()
        value = self.stream.read(size)
        self.control.account(len(value))
        return value

    def readinto(self, buffer):
        self.control.check()
        size = self.stream.readinto(buffer)
        self.control.account(size or 0)
        return size


def verify_archive(path, original_sha, original_bytes, control):
    value, size = hashlib.sha256(), 0
    with Path(path).open('rb') as stream:
        with zstd.ZstdDecompressor().stream_reader(CountedReader(stream, control)) as reader:
            while True:
                control.check()
                block = reader.read(CHUNK)
                if not block:
                    break
                value.update(block)
                size += len(block)
                control.account(len(block))
    if (value.hexdigest(), size) != (original_sha, original_bytes):
        raise ValueError('Independent decompression SHA/size differs')
    return digest(path, control)


def archive_one(row, binding, control, safety, *, project=PROJECT, root=ROOT, remove_original=True):
    """Explicit apply transaction; safety callback must recheck current references."""
    source = eligible_path(row['path'], project=project, root=root)
    # A keep-original pilot is a distinct immutable transaction, never a pending
    # production archive that requires promotion or later removal of its source.
    archive = Path(str(source)+('.zst' if remove_original else '.pilot.zst'))
    manifest = Path(str(source)+('.archive.json' if remove_original else '.pilot.archive.json'))
    partial = Path(str(archive)+'.partial-'+str(time.time_ns()))
    if archive.exists() or manifest.exists():
        raise FileExistsError('Existing archive/receipt preserved; no implicit repeat')
    control.check()
    if snapshot(source) != row['stat']:
        raise ValueError('Reviewed source stat changed')
    safety(source)
    if psutil.disk_usage(source.parent).free < RESERVE+row['stat']['bytes']+CHUNK:
        raise RuntimeError('Need source-sized archive transient above12GiB reserve')
    published = False
    try:
        fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, 'rb') as original:
            fcntl.flock(original, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if os.fstat(original.fileno()).st_ino != row['stat']['inode']:
                raise ValueError('Source identity changed at open')
            sha = hashlib.sha256()
            compressor = zstd.ZstdCompressor(level=1, threads=1).compressobj()
            with partial.open('xb') as output:
                while True:
                    control.check()
                    block = original.read(CHUNK)
                    if not block:
                        break
                    sha.update(block)
                    compressed = compressor.compress(block)
                    output.write(compressed)
                    control.account(len(block)+len(compressed))
                tail = compressor.flush()
                output.write(tail)
                control.account(len(tail))
                output.flush()
                os.fsync(output.fileno())
            original_sha = sha.hexdigest()
            if row.get('sha256') and row['sha256'] != original_sha:
                raise ValueError('Registered historical source SHA differs')
            if snapshot(source) != row['stat']:
                raise ValueError('Source modified during compression')
            archive_sha = verify_archive(partial, original_sha, row['stat']['bytes'], control)
            if partial.stat().st_size >= row['stat']['bytes']:
                raise ValueError('No storage gain; source retained with partial archive')
            os.link(partial, archive)
            partial.unlink()
            fsync_dir(source.parent)
            published = True
            receipt = dict(version=VERSION, source=str(source), archive=str(archive),
                           original_stat=row['stat'], original_sha256=original_sha,
                           original_bytes=row['stat']['bytes'], archive_sha256=archive_sha,
                           archive_bytes=archive.stat().st_size, allowlist_binding=binding,
                           zstd_version=zstd.__version__, level=1, threads=1,
                           verification='Independent whole archive decompressionSHA+size',
                           state='verified_archive_durable_before_unlink' if remove_original else 'verified_archive_original_retained',
                           utc=time.time(),
                           restore_command=(f'python {Path(__file__).resolve()} restore --manifest {manifest} --session SESSION --stop STOP --apply'
                                            if remove_original else None),
                           pilot_complete_without_promotion=not remove_original)
            durable_json(manifest, receipt)
            # A second whole-source hash catches same-size edits before unlink.
            if digest(source, control) != original_sha or snapshot(source) != row['stat']:
                raise ValueError('Source stat/SHA changed before unlink')
            safety(source)
            control.check()
            if snapshot(source) != row['stat']:
                raise ValueError('Source identity changed after final safety check')
            if not remove_original:
                return receipt
            source.unlink()
            fsync_dir(source.parent)
            durable_json(Path(str(manifest)+'.completed.json'), dict(unlinked=True, utc=time.time(),
                         manifest_sha256=digest(manifest), saved_bytes=row['stat']['bytes']-archive.stat().st_size))
            return receipt
    except BaseException as error:
        failure = Path(str(source)+'.archive_failure-'+str(time.time_ns())+'.json')
        durable_json(failure, dict(error=repr(error), original_exists=source.exists(),
                                  partial=str(partial), archive_published=published, utc=time.time()))
        raise


def restore_one(manifest, control, safety, *, project=PROJECT, root=ROOT):
    manifest = Path(manifest).absolute()
    value = read(manifest)
    source = eligible_path(value['source'], project=project, root=root)
    archive = Path(value['archive'])
    if (value['version'] != VERSION or manifest != Path(str(source)+'.archive.json')
            or archive != Path(str(source)+'.zst')):
        raise ValueError('Restore binding differs')
    if source.exists() or source.is_symlink():
        raise FileExistsError('Restore never overwrites an existing path')
    safety(source)
    control.check()
    if psutil.disk_usage(source.parent).free < RESERVE+value['original_bytes']+CHUNK:
        raise RuntimeError('Insufficient restore transient above12GiB reserve')
    if digest(archive, control) != value['archive_sha256']:
        raise ValueError('Archive bytes differ')
    temporary = Path(str(source)+'.restore.partial-'+str(time.time_ns()))
    sha, size = hashlib.sha256(), 0
    with archive.open('rb') as stream, temporary.open('xb') as output:
        with zstd.ZstdDecompressor().stream_reader(CountedReader(stream, control)) as reader:
            while True:
                control.check()
                block = reader.read(CHUNK)
                if not block:
                    break
                output.write(block)
                sha.update(block)
                size += len(block)
                control.account(len(block))
        output.flush()
        os.fsync(output.fileno())
    if (sha.hexdigest(), size) != (value['original_sha256'], value['original_bytes']):
        raise ValueError('Restore SHA/size differs; partial preserved')
    os.chmod(temporary, value['original_stat']['mode'])
    os.utime(temporary, ns=(value['original_stat']['mtime_ns'], value['original_stat']['mtime_ns']))
    with temporary.open('rb') as stream:
        os.fsync(stream.fileno())
    safety(source)
    control.check()
    os.link(temporary, source)  # atomic no-overwrite, even after a concurrent creator
    temporary.unlink()
    fsync_dir(source.parent)
    durable_json(Path(str(manifest)+'.restored-'+str(time.time_ns())+'.json'),
                 dict(source=str(source), sha256=sha.hexdigest(), bytes=size, utc=time.time()))
    return value


def default_guards():
    folder = PROJECT/'outputs/diagnostics/tight_entryfix_20261121_01'
    return [p for p in (folder/'cleanup_manifest.json', folder/'cleanup_additional_manifest.json') if p.exists()]


def plan(output, guards):
    output = Path(output).absolute()
    if not output.is_relative_to(AUDIT) or output.parent.resolve() != AUDIT:
        raise ValueError('Allowlist plans must be new files in this AUDIT directory')
    inventory = AUDIT/'raw_lossless_samples_inventory.json'
    protected = collect_protected(guard_manifests=guards)
    rows = []
    for row in read(inventory)['candidates']:
        if Path(row['path']).name != 'numeric.h5':
            continue
        path = eligible_path(row['path'])
        if str(path) in protected:
            continue
        current = snapshot(path)
        if ((current['bytes'], current['inode']) != (row['bytes'], row['inode'])
                or abs(current['mtime_ns']/1e9-row['mtime']) > 1e-6):
            continue
        rows.append(dict(path=str(path), stat=current))
    value = dict(version=VERSION, utc=time.time(), project=str(PROJECT), root=str(ROOT),
                 inventory=str(inventory), inventory_sha256=digest(inventory),
                 guard_manifests=[dict(path=str(p.resolve()), sha256=digest(p)) for p in guards],
                 watcher=str(AUDIT/'resource_watch_v4.py'), watcher_sha256=digest(AUDIT/'resource_watch_v4.py'),
                 rows=rows, review='Root must select exact rows and review SHA before apply; dry-run plan only',
                 tool_sha256=digest(Path(__file__).resolve()))
    durable_json(output, value)
    return dict(allowlist=str(output), sha256=digest(output), files=len(rows), bytes=sum(r['stat']['bytes'] for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    make = sub.add_parser('plan'); make.add_argument('--output', type=Path, required=True)
    make.add_argument('--guard-manifest', type=Path, action='append', default=[])
    apply = sub.add_parser('archive')
    apply.add_argument('--allowlist', type=Path, required=True)
    apply.add_argument('--allowlist-sha256', required=True)
    apply.add_argument('--limit', type=int, default=1, help='Whole-file pilot default1; explicit larger limit needed')
    apply.add_argument('--keep-original', action='store_true', help='Verified whole-file pilot only; never unlink source')
    restore = sub.add_parser('restore'); restore.add_argument('--manifest', type=Path, required=True)
    for item in (apply, restore):
        item.add_argument('--session', type=Path, required=True)
        item.add_argument('--stop', type=Path, required=True)
        item.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    if args.command == 'plan':
        print(json.dumps(plan(args.output, default_guards()+args.guard_manifest), indent=2)); return
    session = read(args.session)
    control = Control(float(session['deadline']), args.stop)
    if args.command == 'archive':
        if digest(args.allowlist) != args.allowlist_sha256:
            raise ValueError('Root-reviewed allowlist SHA differs')
        value = read(args.allowlist)
        if value.get('pilot_only') and not args.keep_original:
            raise ValueError('Pilot-only allowlist requires --keep-original')
        if value['version'] != VERSION or value['project'] != str(PROJECT) or value['root'] != str(ROOT):
            raise ValueError('Exact project/root allowlist required')
        if value.get('tool_sha256') != digest(Path(__file__).resolve()):
            raise ValueError('Root-reviewed archive tool source changed')
        inventory = AUDIT/'raw_lossless_samples_inventory.json'
        if (Path(value['inventory']) != inventory or digest(inventory) != value['inventory_sha256']):
            raise ValueError('Exact historical candidate inventory changed')
        approved = {row['path'] for row in read(inventory)['candidates']
                    if Path(row['path']).name == 'numeric.h5' and not row.get('active_source')}
        if not 0 < args.limit <= len(value['rows']):
            raise ValueError('Explicit positive bounded file limit required')
        guards = []
        for guard in value['guard_manifests']:
            if digest(guard['path']) != guard['sha256']:
                raise ValueError('Historical protection guard changed')
            guards.append(Path(guard['path']))
        watcher = Path(value['watcher'])
        if watcher != AUDIT/'resource_watch_v4.py' or digest(watcher) != value['watcher_sha256']:
            raise ValueError('Registered external v4 detector changed')
        selected = value['rows'][:args.limit]
        if len({row['path'] for row in selected}) != len(selected):
            raise ValueError('Duplicate allowlist path')
        def safety(path):
            external_check()
            if str(path) in bounded_inspection(lambda: collect_protected(guard_manifests=guards)):
                raise ValueError('Current or historical protected source')
            live_references(path)
        for row in selected:
            eligible_path(row['path'])
            if row['path'] not in approved or row['path'] in collect_protected(guard_manifests=guards):
                raise ValueError('Path is not in reviewed historical nonprotected numeric candidates')
            if snapshot(row['path']) != row['stat']:
                raise ValueError('Reviewed source changed')
        if not args.apply:
            print(json.dumps(dict(dry_run=True, files=len(selected), rows=selected), indent=2)); return
        os.nice(19)
        psutil.Process().ionice(psutil.IOPRIO_CLASS_IDLE)
        external_check = make_external_checker(watcher)
        control.external_check = external_check
        for row in selected:
            # External checks also run at <=1s scheduling intervals inside all
            # compression/decompression/hash loops and rate-limit waits.
            archive_one(row, dict(path=str(args.allowlist.resolve()), sha256=args.allowlist_sha256), control, safety,
                        remove_original=not args.keep_original)
    else:
        value = read(args.manifest)
        eligible_path(value['source'])
        if not args.apply:
            print(json.dumps(dict(dry_run=True, restore=value['source']), indent=2)); return
        os.nice(19)
        psutil.Process().ionice(psutil.IOPRIO_CLASS_IDLE)
        external_check = make_external_checker(AUDIT/'resource_watch_v4.py')
        control.external_check = external_check
        def safety(path):
            external_check()
            live_references(path)
        restore_one(args.manifest, control, safety)


if __name__ == '__main__':
    main()
