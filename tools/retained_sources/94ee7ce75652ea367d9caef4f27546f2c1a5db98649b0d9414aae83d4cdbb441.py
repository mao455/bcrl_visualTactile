"""Isolated CPU/filesystem coverage for leased cold archives."""
import errno
import hashlib
import mmap
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import leased_numeric_archive as module


class LeasedArchives(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.project = Path(self.tmp.name)
        self.root = self.project/'outputs/visuotactile/run/current'
        self.source = self.project/'outputs/visuotactile/run/cold/case/numeric.h5'
        self.source.parent.mkdir(parents=True)
        self.payload = bytes(range(251))*1024
        self.source.write_bytes(self.payload)
        self.row = dict(path=str(self.source), stat=module.base.snapshot(self.source))
        self.control = module.Control(time.time()+20, self.project/'STOP')

    def tearDown(self):
        self.tmp.cleanup()

    def archive(self, **kwargs):
        return module.archive(self.row, {'fixture': True}, self.control, lambda p:None,
            project=self.project, root=self.root, **kwargs)

    def test_roundtrip_and_existing_restore(self):
        receipt = self.archive()
        self.assertFalse(self.source.exists())
        self.assertEqual(receipt['original_sha256'], hashlib.sha256(self.payload).hexdigest())
        manifest = Path(str(self.source)+'.archive.json')
        self.assertTrue(Path(str(manifest)+'.completed.json').exists())
        module.base.restore_one(manifest, self.control, lambda p:None, project=self.project, root=self.root)
        self.assertEqual(self.source.read_bytes(), self.payload)
        self.assertEqual(self.source.stat().st_mtime_ns, self.row['stat']['mtime_ns'])

    def test_pilot_retains_original_and_all_bytes(self):
        receipt = self.archive(keep_original=True)
        self.assertEqual(self.source.read_bytes(), self.payload)
        self.assertEqual(receipt['state'], 'verified_archive_original_retained')
        self.assertIsNone(receipt['restore_command'])
        self.assertEqual(module.base.snapshot(self.source), self.row['stat'])

    def test_existing_reader_blocks_lease(self):
        with self.source.open('rb'):
            with self.assertRaises(OSError) as exc:
                self.archive()
        self.assertIn(exc.exception.errno, (errno.EAGAIN, errno.EACCES))
        self.assertEqual(self.source.read_bytes(), self.payload)
        self.assertFalse(Path(str(self.source)+'.zst').exists())

    def test_existing_writer_blocks_lease(self):
        with self.source.open('r+b'):
            with self.assertRaises(OSError):
                self.archive()
        self.assertEqual(self.source.read_bytes(), self.payload)

    def test_detached_memory_mapping_blocks_lease(self):
        stream = self.source.open('rb')
        memory = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        stream.close()
        try:
            with self.assertRaises(OSError):
                self.archive()
        finally:
            memory.close()
        self.assertEqual(self.source.read_bytes(), self.payload)

    def test_foreign_reader_triggers_abort_and_lease_release(self):
        code = 'import os,sys;\ntry:\n fd=os.open(sys.argv[1],os.O_RDONLY|os.O_NONBLOCK);os.close(fd);sys.exit(9)\nexcept BlockingIOError:sys.exit(0)'
        with module.exclusive_source(self.source) as (fd, check):
            check()
            result = subprocess.run([sys.executable, '-c', code, str(self.source)], timeout=3)
            self.assertEqual(result.returncode, 0)
            with self.assertRaises(module.LeaseInterrupted):
                check()
        self.assertEqual(self.source.read_bytes(), self.payload)

    def test_bad_expected_sha_retains_original(self):
        self.row['sha256'] = '0'*64
        with self.assertRaisesRegex(ValueError, 'original SHA'):
            self.archive()
        self.assertTrue(self.source.exists())
        self.assertFalse(Path(str(self.source)+'.zst').exists())

    def test_decode_failure_retains_original(self):
        with patch.object(module.base, 'verify_archive', side_effect=ValueError('decode failed')):
            with self.assertRaisesRegex(ValueError, 'decode failed'):
                self.archive()
        self.assertEqual(self.source.read_bytes(), self.payload)

    def test_existing_target_never_overwritten(self):
        target = Path(str(self.source)+'.zst'); target.write_bytes(b'old')
        with self.assertRaises(FileExistsError):
            self.archive()
        self.assertEqual(target.read_bytes(), b'old')
        self.assertEqual(self.source.read_bytes(), self.payload)

    def test_changed_source_rejected(self):
        self.source.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'identity changed'):
            self.archive()
        self.assertEqual(self.source.read_bytes(), b'changed')

    def test_stop_rejected(self):
        self.control.stop.touch()
        with self.assertRaises(TimeoutError):
            self.archive()
        self.assertTrue(self.source.exists())

    def test_pacing_deadline_crossed_never_sleeps_negative(self):
        self.control.started = 0
        with patch.object(module.time, 'monotonic', side_effect=[.5, 1.1]), patch.object(module.time, 'sleep') as sleep:
            self.control.account(self.control.rate)
        sleep.assert_called_once_with(.1)

    def test_external_work_rejected(self):
        def external():
            raise RuntimeError('external busy')
        self.control.external_check = external
        with self.assertRaisesRegex(RuntimeError, 'external busy'):
            self.archive()
        self.assertTrue(self.source.exists())

    def test_safety_failure_before_unlink_retains_source(self):
        calls = []
        def safety(path):
            calls.append(path)
            if len(calls) == 2:
                raise RuntimeError('protected now')
        with self.assertRaisesRegex(RuntimeError, 'protected now'):
            module.archive(self.row, {}, self.control, safety, project=self.project, root=self.root)
        self.assertEqual(self.source.read_bytes(), self.payload)

    def test_original_unlink_failure_keeps_durable_archive(self):
        unlink = Path.unlink
        def fail_source(path, *a, **kw):
            if path == self.source:
                raise OSError('fixture unlink failure')
            return unlink(path, *a, **kw)
        with patch.object(Path, 'unlink', fail_source):
            with self.assertRaisesRegex(OSError, 'fixture unlink failure'):
                self.archive()
        self.assertEqual(self.source.read_bytes(), self.payload)
        self.assertTrue(Path(str(self.source)+'.zst').exists())
        self.assertTrue(Path(str(self.source)+'.archive.json').exists())

    def test_current_run_and_symlink_rejected(self):
        bad = self.root/'case/numeric.h5'; bad.parent.mkdir(parents=True); bad.write_bytes(self.payload)
        for path in (bad, self.project/'numeric.h5'):
            if path != bad:
                path.symlink_to(self.source)
            row = dict(path=str(path), stat=self.row['stat'])
            with self.assertRaises(ValueError):
                module.archive(row, {}, self.control, lambda p:None, project=self.project, root=self.root)


if __name__ == '__main__':
    unittest.main()
