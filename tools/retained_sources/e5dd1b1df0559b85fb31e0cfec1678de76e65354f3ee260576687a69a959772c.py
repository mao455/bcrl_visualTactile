"""Tiny temporary HDF5 transactions only; never touches the real candidate set."""
import importlib.util
import io
import json
import os
from pathlib import Path
import signal
import tempfile
import time
import unittest
from unittest import mock

import h5py

spec = importlib.util.spec_from_file_location('numeric_archive_test_target', Path(__file__).with_name('archive_historical_numeric.py'))
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


class FastControl:
    def check(self):
        pass

    def account(self, size):
        pass


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.project = Path(self.temporary.name)
        self.root = self.project/'outputs/visuotactile/run/current'
        self.source = self.project/'outputs/visuotactile/run/closed/wave/case/numeric.h5'
        self.source.parent.mkdir(parents=True)
        with h5py.File(self.source, 'w') as stream:
            stream.create_dataset('episode/transition/history', (128, 64), dtype='f4')
        os.chmod(self.source, 0o640)
        os.utime(self.source, ns=(1_700_000_000_123456789, 1_700_000_000_123456789))
        self.original = self.source.read_bytes()
        self.row = dict(path=str(self.source), stat=tool.snapshot(self.source))
        self.guard = lambda path: None
        self.control = FastControl()
        self.kw = dict(project=self.project, root=self.root)
        self.manifest = Path(str(self.source)+'.archive.json')

    def tearDown(self):
        self.temporary.cleanup()

    def archive(self, safety=None):
        return tool.archive_one(self.row, {'sha256': 'reviewed'}, self.control, safety or self.guard, **self.kw)

    def test_full_archive_restore_exact_sha_bytes_mode_mtime(self):
        result = self.archive()
        self.assertFalse(self.source.exists())
        self.assertTrue(self.manifest.exists())
        self.assertEqual(result['original_stat'], self.row['stat'])
        self.assertLess(result['archive_bytes'], len(self.original))
        tool.restore_one(self.manifest, self.control, self.guard, **self.kw)
        self.assertEqual(self.source.read_bytes(), self.original)
        self.assertEqual(self.source.stat().st_mtime_ns, self.row['stat']['mtime_ns'])
        self.assertEqual(self.source.stat().st_mode & 0o777, 0o640)
        with h5py.File(self.source, 'r') as stream:
            self.assertEqual(stream['episode/transition/history'].shape, (128, 64))

    def test_existing_restore_never_overwrites(self):
        self.archive()
        self.source.write_bytes(b'new file must survive')
        with self.assertRaises(FileExistsError):
            tool.restore_one(self.manifest, self.control, self.guard, **self.kw)
        self.assertEqual(self.source.read_bytes(), b'new file must survive')

    def test_wholefile_pilot_keeps_original(self):
        result = tool.archive_one(self.row, {'sha256': 'reviewed'}, self.control, self.guard,
                                  remove_original=False, **self.kw)
        self.assertEqual(self.source.read_bytes(), self.original)
        self.assertEqual(result['state'], 'verified_archive_original_retained')
        self.assertTrue(Path(str(self.source)+'.pilot.archive.json').exists())
        self.assertTrue(Path(str(self.source)+'.pilot.zst').exists())
        self.assertIsNone(result['restore_command'])
        self.assertTrue(result['pilot_complete_without_promotion'])
        self.assertFalse(self.manifest.exists())
        self.assertFalse(Path(str(self.manifest)+'.completed.json').exists())

    def test_concurrent_restore_creator_wins_without_overwrite(self):
        self.archive()
        calls = []
        def create_on_publish(path):
            calls.append(path)
            if len(calls) == 2:
                path.write_bytes(b'concurrent')
        with self.assertRaises(FileExistsError):
            tool.restore_one(self.manifest, self.control, create_on_publish, **self.kw)
        self.assertEqual(self.source.read_bytes(), b'concurrent')

    def test_corrupt_archive_restore_keeps_original_absent_and_evidence(self):
        self.archive()
        archive = Path(str(self.source)+'.zst')
        archive.write_bytes(archive.read_bytes()+b'corruption')
        with self.assertRaisesRegex(ValueError, 'Archive bytes differ'):
            tool.restore_one(self.manifest, self.control, self.guard, **self.kw)
        self.assertFalse(self.source.exists())
        self.assertTrue(self.manifest.exists())

    def test_reviewed_source_change_blocks_before_any_archive(self):
        self.source.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'stat changed'):
            self.archive()
        self.assertEqual(self.source.read_bytes(), b'changed')
        self.assertFalse(self.manifest.exists())

    def test_current_root_rawdata_symlink_and_hardlink_rejected(self):
        with self.assertRaises(ValueError):
            tool.eligible_path(self.root/'numeric.h5', **self.kw)
        with self.assertRaises(ValueError):
            tool.eligible_path(self.project/'outputs/visuotactile/data/close_v4/numeric.h5', **self.kw)
        with self.assertRaises(ValueError):
            tool.eligible_path(self.source.with_name('data.h5'), **self.kw)
        alias = self.source.with_name('alias')
        alias.symlink_to(self.source.parent, target_is_directory=True)
        with self.assertRaises(ValueError):
            tool.eligible_path(alias/'numeric.h5', **self.kw)
        os.link(self.source, self.source.with_name('hardlink'))
        with self.assertRaisesRegex(ValueError, 'Single-link'):
            tool.snapshot(self.source)

    def test_final_external_or_live_reference_blocks_unlink(self):
        calls = []
        def block_final(path):
            calls.append(path)
            if len(calls) == 2:
                self.assertTrue(self.manifest.exists())
                raise RuntimeError('external appeared')
        with self.assertRaisesRegex(RuntimeError, 'external appeared'):
            self.archive(block_final)
        self.assertEqual(self.source.read_bytes(), self.original)
        self.assertTrue(self.manifest.exists())
        self.assertTrue(list(self.source.parent.glob('*.archive_failure-*.json')))

    def test_failed_durable_manifest_keeps_original(self):
        original_write = tool.durable_json
        def fail_manifest(path, value):
            if Path(path) == self.manifest:
                raise OSError('manifest fsync failed')
            return original_write(path, value)
        with mock.patch.object(tool, 'durable_json', side_effect=fail_manifest):
            with self.assertRaisesRegex(OSError, 'manifest fsync failed'):
                self.archive()
        self.assertEqual(self.source.read_bytes(), self.original)
        self.assertFalse(self.manifest.exists())

    def test_registered_sha_failure_retains_source_and_partial(self):
        self.row['sha256'] = '0'*64
        with self.assertRaisesRegex(ValueError, 'source SHA differs'):
            self.archive()
        self.assertEqual(self.source.read_bytes(), self.original)
        self.assertTrue(list(self.source.parent.glob('*.zst.partial-*')))

    def test_independent_decompression_verification_failure_retains_source(self):
        with mock.patch.object(tool, 'verify_archive', side_effect=ValueError('verification failed')):
            with self.assertRaisesRegex(ValueError, 'verification failed'):
                self.archive()
        self.assertEqual(self.source.read_bytes(), self.original)
        self.assertFalse(self.manifest.exists())

    def test_final_whole_source_hash_detects_edit(self):
        original_verify = tool.verify_archive
        def edit_after_archive(*args):
            result = original_verify(*args)
            self.source.write_bytes(b'a'*len(self.original))
            return result
        with mock.patch.object(tool, 'verify_archive', side_effect=edit_after_archive):
            with self.assertRaisesRegex(ValueError, 'Source stat/SHA changed'):
                self.archive()
        self.assertEqual(self.source.read_bytes(), b'a'*len(self.original))

    def test_stop_deadline_and_rate(self):
        stop = self.project/'STOP'
        with self.assertRaises(ValueError):
            tool.Control(time.time()-1, stop)
        with self.assertRaises(ValueError):
            tool.Control(time.time()+10, stop, rate=tool.RATE+1)
        control = tool.Control(time.time()+10, stop)
        stop.touch()
        with self.assertRaises(TimeoutError):
            control.check()

    def test_stop_during_stream_keeps_original_and_partial(self):
        class StopOnBytes(FastControl):
            def account(self, size):
                raise TimeoutError('STOP during compression')
        self.control = StopOnBytes()
        with self.assertRaisesRegex(TimeoutError, 'STOP during compression'):
            self.archive()
        self.assertEqual(self.source.read_bytes(), self.original)
        self.assertTrue(list(self.source.parent.glob('*.zst.partial-*')))

    def test_external_appears_midcompression_retains_original(self):
        def external():
            if self.control.bytes:
                raise RuntimeError('external appeared midstream')
        self.control = tool.Control(time.time()+5, self.project/'STOP',
                                    external_check=external, interval=.000001)
        with mock.patch.object(tool, 'CHUNK', 128):
            with self.assertRaisesRegex(RuntimeError, 'external appeared midstream'):
                self.archive()
        self.assertGreater(self.control.bytes, 0)
        self.assertLess(self.control.bytes, len(self.original))
        self.assertEqual(self.source.read_bytes(), self.original)
        self.assertFalse(self.manifest.exists())
        self.assertTrue(list(self.source.parent.glob('*.zst.partial-*')))

    def test_external_appears_during_hash(self):
        def external():
            if control.bytes:
                raise RuntimeError('external during hash')
        control = tool.Control(time.time()+5, self.project/'STOP',
                               external_check=external, interval=.000001)
        with mock.patch.object(tool, 'CHUNK', 128):
            with self.assertRaisesRegex(RuntimeError, 'external during hash'):
                tool.digest(self.source, control)
        self.assertEqual(self.source.read_bytes(), self.original)

    def test_external_appears_during_independent_decompression(self):
        archive = self.source.with_name('test.zst')
        archive.write_bytes(tool.zstd.ZstdCompressor().compress(self.original))
        def external():
            if control.bytes:
                raise RuntimeError('external during decompression')
        control = tool.Control(time.time()+5, self.project/'STOP',
                               external_check=external, interval=.000001)
        with mock.patch.object(tool, 'CHUNK', 128):
            with self.assertRaisesRegex(RuntimeError, 'external during decompression'):
                tool.verify_archive(archive, tool.digest(self.source), len(self.original), control)
        self.assertEqual(self.source.read_bytes(), self.original)

    def test_detector_timeout_aborts_and_keeps_original(self):
        watcher = self.project/'slow_detector.py'
        watcher.write_text('import time\ndef external_test_processes():\n    time.sleep(2)\n    return dict(processes=[], errors=[])\n')
        original_bound = tool.bounded_inspection
        previous_handler = signal.getsignal(signal.SIGALRM)
        start = time.monotonic()
        with mock.patch.object(tool, 'bounded_inspection',
                               side_effect=lambda callback: original_bound(callback, timeout=.02)):
            checker = tool.make_external_checker(watcher)
            self.control = tool.Control(time.time()+5, self.project/'STOP', external_check=checker)
            with self.assertRaisesRegex(TimeoutError, 'inspection exceeded'):
                self.archive()
        self.assertLess(time.monotonic()-start, .5)
        self.assertEqual(self.source.read_bytes(), self.original)
        self.assertEqual(signal.getsignal(signal.SIGALRM), previous_handler)
        self.assertEqual(signal.getitimer(signal.ITIMER_REAL), (0., 0.))

    def test_live_scan_timeout_cannot_be_swallowed_as_oserror(self):
        def stalled_scan(path):
            try:
                time.sleep(2)
            except OSError:
                pass
        original_bound = tool.bounded_inspection
        with mock.patch.object(tool, '_live_references', side_effect=stalled_scan):
            with mock.patch.object(tool, 'bounded_inspection',
                                   side_effect=lambda callback: original_bound(callback, timeout=.02)):
                with self.assertRaisesRegex(TimeoutError, 'inspection exceeded'):
                    tool.live_references(self.source)
        self.assertEqual(self.source.read_bytes(), self.original)

    def test_existing_alarm_is_never_replaced(self):
        signal.setitimer(signal.ITIMER_REAL, 5)
        try:
            with self.assertRaisesRegex(RuntimeError, 'Existing process alarm'):
                tool.bounded_inspection(lambda: None)
            self.assertGreater(signal.getitimer(signal.ITIMER_REAL)[0], 4)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)

    def test_mapped_reference_scan_decodes_kernel_path_escapes(self):
        source = self.source.with_name('numeric x.h5')
        process = mock.Mock(pid=999)
        process.info = {'uids': mock.Mock(real=os.getuid())}
        process.status.return_value = tool.psutil.STATUS_RUNNING
        process.open_files.return_value = []
        process.cmdline.return_value = []
        path = os.fsencode(str(source)).replace(b' ', rb'\040')
        maps = b'001-002 r--p 00000000 08:01 123 '+path+b'\n'
        with mock.patch.object(tool.psutil, 'process_iter', return_value=[process]):
            with mock.patch('builtins.open', return_value=io.BytesIO(maps)):
                with self.assertRaisesRegex(RuntimeError, 'Live reference'):
                    tool.live_references(source)

    def test_protection_guards_and_active_source_manifest(self):
        state = self.root/'A/state_data'
        state.mkdir(parents=True)
        (state/'data.json').write_text(json.dumps({'entries': {'x': {'path': str(self.source)}}}))
        guard = self.project/'guard.json'
        guard.write_text(json.dumps({'protected': {str(self.source.with_name('other.h5')): {'sha256': 'a'*64}}}))
        protected = tool.collect_protected(self.root, [guard])
        self.assertIn(str(self.source), protected)
        self.assertIn(str(self.source.with_name('other.h5')), protected)

    def test_current_demonstration_also_protects_sibling_numeric(self):
        state = self.root/'A/state_data'
        state.mkdir(parents=True)
        demonstration = self.source.parent/'demonstration/data.h5'
        (state/'data.json').write_text(json.dumps({'entries': {'x': {'path': str(demonstration)}}}))
        self.assertIn(str(self.source), tool.collect_protected(self.root))


if __name__ == '__main__':
    unittest.main()
