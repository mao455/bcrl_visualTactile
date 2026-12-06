"""Byte-exact cold numeric archives with kernel-enforced exclusive file leases.

This independent storage utility never edits production or run orchestration.
It preserves the original source until a durable, fully decoded archive exists.
An exclusive Linux write lease replaces uncertain whole-system FD scans: lease
acquisition fails with an existing reader/writer, and a new open requests a break.
Only original allowlisted, nonprotected historical numeric files are eligible.
"""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

import archive_historical_numeric as base

VERSION = 'leased_historical_numeric_archive_v1'


class LeaseInterrupted(RuntimeError):
    pass


class Control(base.Control):
    def account(self, size):
        """Compute the sleep once; inspections may cross the pacing deadline."""
        self.bytes += size
        while True:
            self.check()
            remaining = self.bytes/self.rate-(time.monotonic()-self.started)
            if remaining <= 0:
                break
            time.sleep(min(.1, remaining))
        self.check()


@contextlib.contextmanager
def exclusive_source(path):
    """A single read descriptor; opening this path again would break our lease."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    previous = signal.getsignal(signal.SIGIO)
    interrupted = []
    def requested(signum, frame):
        interrupted.append(True)
    signal.signal(signal.SIGIO, requested)
    leased = False
    try:
        fcntl.fcntl(fd, fcntl.F_SETOWN, os.getpid())
        fcntl.fcntl(fd, fcntl.F_SETLEASE, fcntl.F_WRLCK)
        leased = True
        def check():
            if interrupted or fcntl.fcntl(fd, fcntl.F_GETLEASE) != fcntl.F_WRLCK:
                raise LeaseInterrupted('Another opener requested the exclusively leased source; original retained')
        yield fd, check
    finally:
        if leased:
            fcntl.fcntl(fd, fcntl.F_SETLEASE, fcntl.F_UNLCK)
        os.close(fd)
        signal.signal(signal.SIGIO, previous)


def source_blocks(fd, control, check):
    offset = 0
    while True:
        control.check(); check()
        block = os.pread(fd, base.CHUNK, offset)
        if not block:
            return
        offset += len(block)
        control.account(len(block))
        check()
        yield block


def source_digest(fd, control, check):
    value = hashlib.sha256()
    for block in source_blocks(fd, control, check):
        value.update(block)
    return value.hexdigest()


def archive(row, binding, control, safety, *, keep_original=False,
            project=base.PROJECT, root=base.ROOT):
    source = base.eligible_path(row['path'], project=project, root=root)
    suffix = '.lease-pilot.zst' if keep_original else '.zst'
    target = Path(str(source)+suffix)
    manifest = Path(str(source)+('.lease-pilot.archive.json' if keep_original else '.archive.json'))
    if target.exists() or manifest.exists():
        raise FileExistsError('Preserve existing archive and receipt')
    if base.snapshot(source) != row['stat']:
        raise ValueError('Reviewed source identity changed')
    safety(source); control.check()
    if base.psutil.disk_usage(source.parent).free < base.RESERVE+row['stat']['bytes']+base.CHUNK:
        raise RuntimeError('Archive transient would cross the original disk reserve')
    partial = Path(str(target)+'.partial-'+str(time.time_ns()))
    published = False
    try:
        with exclusive_source(source) as (fd, lease_check):
            old_checker = control.external_check
            def check_all():
                lease_check()
                if old_checker:
                    old_checker()
                lease_check()
            control.external_check = check_all
            try:
                lease_check()
                if os.fstat(fd).st_ino != row['stat']['inode'] or base.snapshot(source) != row['stat']:
                    raise ValueError('Source changed during lease acquisition')
                value = hashlib.sha256()
                compressor = base.zstd.ZstdCompressor(level=1, threads=1).compressobj()
                with partial.open('xb') as output:
                    for block in source_blocks(fd, control, lease_check):
                        value.update(block)
                        compressed = compressor.compress(block)
                        output.write(compressed); control.account(len(compressed))
                    tail = compressor.flush()
                    output.write(tail); control.account(len(tail))
                    output.flush(); os.fsync(output.fileno())
                original_sha = value.hexdigest()
                if row.get('sha256') and row['sha256'] != original_sha:
                    raise ValueError('Registered original SHA differs')
                archive_sha = base.verify_archive(partial, original_sha, row['stat']['bytes'], control)
                lease_check(); control.check()
                if partial.stat().st_size >= row['stat']['bytes']:
                    raise ValueError('No actual storage saving; original retained')
                if source_digest(fd, control, lease_check) != original_sha or base.snapshot(source) != row['stat']:
                    raise ValueError('Final original SHA/stat differs')
                safety(source); lease_check(); control.check()
                os.link(partial, target); partial.unlink(); base.fsync_dir(source.parent)
                published = True
                receipt = dict(version=base.VERSION, storage_implementation=VERSION,
                    source=str(source), archive=str(target), original_stat=row['stat'],
                    original_sha256=original_sha, original_bytes=row['stat']['bytes'],
                    archive_sha256=archive_sha, archive_bytes=target.stat().st_size,
                    allowlist_binding=binding, zstd_version=base.zstd.__version__, level=1, threads=1,
                    verification='Full independent decoded SHA/size, second leased-source SHA and stable stat',
                    exclusion='Linux exclusive write lease covers every process, including uninspectable system services; new open requests abort at cooperative checks',
                    state='verified_archive_original_retained' if keep_original else 'verified_archive_durable_before_unlink',
                    utc=time.time(), pilot_complete_without_promotion=keep_original,
                    restore_command=None if keep_original else f'{sys.executable} {Path(__file__).resolve()} restore --manifest {manifest} --session SESSION --stop STOP --apply',
                    limitation='A new open racing the final lease check/unlink can fail until exact restoration. Only closed, nonprotected historical files are eligible; no zero-interference claim.')
                base.durable_json(manifest, receipt)
                lease_check(); control.check()
                if base.snapshot(source) != row['stat']:
                    raise ValueError('Source changed before final publication')
                if not keep_original:
                    source.unlink(); base.fsync_dir(source.parent)
                    base.durable_json(Path(str(manifest)+'.completed.json'), dict(unlinked=True, utc=time.time(),
                        manifest_sha256=base.digest(manifest), saved_bytes=row['stat']['bytes']-target.stat().st_size,
                        exclusive_lease_held_at_unlink=True))
                return receipt
            finally:
                control.external_check = old_checker
    except BaseException as exc:
        base.durable_json(Path(str(source)+'.lease_archive_failure-'+str(time.time_ns())+'.json'),
            dict(error=repr(exc), original_exists=source.exists(), archive_published=published,
                 partial=str(partial), utc=time.time()))
        raise


def validate_allowlist(path, expected, *, require_tool=True):
    if base.digest(path) != expected:
        raise ValueError('Reviewed original allowlist changed')
    value = base.read(path)
    if value['version'] != base.VERSION or value['project'] != str(base.PROJECT) or value['root'] != str(base.ROOT):
        raise ValueError('Original allowlist root/version differs')
    if require_tool and value['tool_sha256'] != base.digest(base.__file__):
        raise ValueError('Original reviewed archiver changed')
    inventory = base.AUDIT/'raw_lossless_samples_inventory.json'
    if str(inventory) != value['inventory'] or base.digest(inventory) != value['inventory_sha256']:
        raise ValueError('Original cold inventory changed')
    approved = {r['path'] for r in base.read(inventory)['candidates']
                if Path(r['path']).name == 'numeric.h5' and not r.get('active_source')}
    guards = []
    for guard in value['guard_manifests']:
        if base.digest(guard['path']) != guard['sha256']:
            raise ValueError('Original protection guard changed')
        guards.append(Path(guard['path']))
    if any(row['path'] not in approved for row in value['rows']):
        raise ValueError('Allowlist escaped nonactive numeric inventory')
    watcher = base.AUDIT/'resource_watch_v4.py'
    if value['watcher'] != str(watcher) or value['watcher_sha256'] != base.digest(watcher):
        raise ValueError('Reviewed external detector changed')
    return value, guards


def restore_main():
    parser = argparse.ArgumentParser(description='Restore exact archived bytes to an absent source, with atomic no-overwrite publication')
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--session', type=Path, required=True)
    parser.add_argument('--stop', type=Path, required=True)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args(sys.argv[2:])
    receipt = base.read(args.manifest)
    source = base.eligible_path(receipt['source'])
    if not args.apply:
        print(json.dumps(dict(dry_run=True, source=str(source), bytes=receipt['original_bytes'])))
        return
    control = Control(float(base.read(args.session)['deadline']), args.stop)
    external = base.make_external_checker(base.AUDIT/'resource_watch_v4.py')
    control.external_check = external
    os.nice(19); base.psutil.Process().ionice(base.psutil.IOPRIO_CLASS_IDLE)
    def safety(path):
        external()
        # There is no source inode to inspect or lease. Atomic no-overwrite
        # publication in the existing verifier protects a concurrent creator.
        if path.exists() or path.is_symlink():
            raise FileExistsError('Exact restore never overwrites a source')
    restored = base.restore_one(args.manifest, control, safety)
    print(json.dumps(dict(restored=restored['source'], sha256=restored['original_sha256'])))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'restore':
        return restore_main()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allowlist', type=Path, required=True)
    parser.add_argument('--allowlist-sha256', required=True)
    parser.add_argument('--session', type=Path, required=True)
    parser.add_argument('--stop', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=1)
    parser.add_argument('--keep-original', action='store_true')
    parser.add_argument('--stop-at-main-capacity', action='store_true',
        help='Stop at a completed file when the existing main driver has certified enough disk capacity')
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    value, guards = validate_allowlist(args.allowlist, args.allowlist_sha256)
    if not 0 < args.limit <= len(value['rows']):
        raise ValueError('Finite positive allowlisted limit required')
    if value.get('pilot_only') and not args.keep_original:
        raise ValueError('Pilot-only allowlist cannot reclaim original files')
    rows = value['rows'][:args.limit]
    protected = base.collect_protected(guard_manifests=guards)
    for row in rows:
        base.eligible_path(row['path'])
        if row['path'] in protected or base.snapshot(row['path']) != row['stat']:
            raise ValueError('Protected or changed historical source')
    if not args.apply:
        print(json.dumps(dict(dry_run=True, files=len(rows), bytes=sum(r['stat']['bytes'] for r in rows))))
        return
    args.output.mkdir(exist_ok=False)
    session = base.read(args.session)
    control = Control(float(session['deadline']), args.stop)
    external = base.make_external_checker(base.AUDIT/'resource_watch_v4.py')
    control.external_check = external
    binding = dict(path=str(args.allowlist.resolve()), sha256=args.allowlist_sha256,
        leased_implementation_sha256=base.digest(__file__), output=str(args.output.resolve()))
    base.durable_json(args.output/'registration.json', dict(binding=binding, deadline=session['deadline'],
        limit=args.limit, keep_original=args.keep_original, rate_bytes_s=control.rate, rows=rows,
        stop_at_main_capacity=args.stop_at_main_capacity, utc=time.time()))
    os.nice(19); base.psutil.Process().ionice(base.psutil.IOPRIO_CLASS_IDLE)
    def safety(source):
        external()
        if str(source) in base.bounded_inspection(lambda: base.collect_protected(guard_manifests=guards)):
            raise ValueError('Current or historical protected source')
    completed = []; started = time.time(); capacity_stop = None
    try:
        for row in rows:
            gate = base.AUDIT/'driver_main_recovery05/storage_gate.json'
            if args.stop_at_main_capacity and gate.exists():
                capacity = base.read(gate)
                if capacity.get('ready') is True:
                    capacity_stop = dict(path=str(gate), sha256=base.digest(gate), receipt=capacity)
                    break
            receipt = archive(row, binding, control, safety, keep_original=args.keep_original)
            completed.append(dict(source=row['path'], original_bytes=receipt['original_bytes'],
                archive_bytes=receipt['archive_bytes'], saved_bytes=0 if args.keep_original else receipt['original_bytes']-receipt['archive_bytes']))
            base.durable_json(args.output/f'file_{len(completed):05d}.json', completed[-1])
        base.durable_json(args.output/'complete.json', dict(files=len(completed), saved_bytes=sum(r['saved_bytes'] for r in completed),
            elapsed_s=time.time()-started, utc=time.time(), stopped_at_main_capacity=capacity_stop))
    except BaseException as exc:
        base.durable_json(args.output/'failure.json', dict(error=repr(exc), completed_files=len(completed),
            saved_bytes=sum(r['saved_bytes'] for r in completed), utc=time.time()))
        raise


if __name__ == '__main__':
    main()
