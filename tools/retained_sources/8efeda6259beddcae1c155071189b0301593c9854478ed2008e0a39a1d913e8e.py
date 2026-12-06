import base64
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import finish_after_main_recovery05 as module


class FinalClosure(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        self.root = self.folder/'run'; self.audit = self.folder/'audit'

    def tearDown(self):
        self.tmp.cleanup()

    def put(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def main_fixture(self):
        for folder, stage in (('driver_collection_recovery05', 'collection_suffix_closed'),
            ('driver_main_recovery05', 'main_stages_complete'), ('wait_main_recovery05', 'reviewed_main_closed')):
            self.put(self.audit/folder/'status.json', {'stage':stage})
        self.put(self.audit/'wait_main_recovery05/reviewed_main_exit.json', {'returncode':0})
        for owner in ('owners/collection_recovery05', 'owners/main_cache', 'owners/main_train',
                      'evaluation/development', 'evaluation/test'):
            self.put(self.root/owner/'project_exit.json', {'children_reaped':True})
            self.put(self.root/owner/'project_complete.json', {'stages':1})
        for stage in ('summarize_development','summarize_test','audit_collection_cuda_noise_recovery05'):
            self.put(self.root/'cycle_logs'/(stage+'_exit.json'), {'returncode':0})

    def watch_fixture(self):
        watch = self.folder/'watch'; backup = watch/'resource_watch_v4_backups_original_123'
        target = self.folder/'schedule.json'; raw = b'{ "spacing" : true }\n'
        target.write_bytes(raw)
        self.put(backup/'one.json', dict(path=str(target), existed=True,
            base64=base64.b64encode(raw).decode(), sha256=hashlib.sha256(raw).hexdigest()))
        missing = self.folder/'absent.json'
        self.put(backup/'two.json', dict(path=str(missing), existed=False))
        self.put(watch/'resource_watch_v4_exit.json', dict(pid=123, conflicts=[],
            modified_schedules=0, exact_original_byte_restoration=True))
        return watch, target, missing

    def test_running_or_unstarted_main_is_pending(self):
        self.assertFalse(module.main_receipts_closed(self.root, self.audit))
        self.put(self.audit/'driver_collection_recovery05/status.json', {'stage':'collection_running'})
        self.assertFalse(module.main_receipts_closed(self.root, self.audit))
        self.assertFalse((self.root/'STOP_RESOURCE_WATCH').exists())

    def test_complete_main_accepts_only_closed_owners(self):
        self.main_fixture()
        self.assertTrue(module.main_receipts_closed(self.root, self.audit))
        self.put(self.root/'owners/main_train/project_exit.json', {'children_reaped':False})
        with self.assertRaisesRegex(ValueError, 'not reaped'):
            module.main_receipts_closed(self.root, self.audit)

    def test_main_failure_rejects(self):
        self.main_fixture(); self.put(self.audit/'driver_main_recovery05/failure.json', {'error':'fixture'})
        with self.assertRaisesRegex(ValueError, 'execution failed'):
            module.main_receipts_closed(self.root, self.audit)

    def test_owner_failure_rejects(self):
        self.main_fixture(); self.put(self.root/'evaluation/test/project_failure.json', {'error':'fixture'})
        with self.assertRaisesRegex(ValueError, 'Owner failed'):
            module.main_receipts_closed(self.root, self.audit)

    def test_last_cuda_audit_failure_rejects(self):
        self.main_fixture(); self.put(self.root/'cycle_logs/audit_collection_cuda_noise_recovery05_exit.json', {'returncode':1})
        with self.assertRaisesRegex(ValueError, 'standalone audit'):
            module.main_receipts_closed(self.root, self.audit)

    def test_inactive_success_service_only(self):
        row = dict(ActiveState='inactive',SubState='dead',MainPID='0')
        self.assertTrue(module.service_closed(row))
        self.assertFalse(module.service_closed(dict(row,ActiveState='active')))
        self.assertFalse(module.service_closed(dict(row,MainPID='4')))
        self.assertFalse(module.service_closed(dict(row,ActiveState='failed')))

    def test_exact_original_bytes_and_absence(self):
        watch, target, missing = self.watch_fixture()
        result = module.verify_watch_bytes(watch)
        self.assertEqual(result['backup_paths_verified'],2)
        self.assertTrue(result['exact_original_bytes'])

    def test_semantically_equal_rewrite_still_rejects(self):
        watch, target, missing = self.watch_fixture(); target.write_text('{"spacing":true}\n')
        with self.assertRaisesRegex(ValueError,'differs from original bytes'):
            module.verify_watch_bytes(watch)

    def test_originally_absent_file_must_disappear(self):
        watch, target, missing = self.watch_fixture(); missing.touch()
        with self.assertRaisesRegex(ValueError,'Originally absent'):
            module.verify_watch_bytes(watch)

    def test_conflict_rejects_even_with_zero_modified(self):
        watch, target, missing = self.watch_fixture()
        value = module.read(watch/'resource_watch_v4_exit.json'); value['conflicts']=['fixture']
        self.put(watch/'resource_watch_v4_exit.json',value)
        with self.assertRaisesRegex(ValueError,'conflicts'):
            module.verify_watch_bytes(watch)

    def test_wrong_watcher_identity_rejects(self):
        watch, target, missing = self.watch_fixture()
        value = module.read(watch/'resource_watch_v4_exit.json');value['pid']=456
        self.put(watch/'resource_watch_v4_exit.json',value)
        with self.assertRaisesRegex(ValueError,'backup directory'):
            module.verify_watch_bytes(watch)

    def test_replaced_watcher_even_with_backup_rejects(self):
        watch,target,missing=self.watch_fixture()
        with self.assertRaisesRegex(ValueError,'registered live watcher'):
            module.verify_watch_bytes(watch, expected_pid=456)

    def test_schedule_symlink_rejects(self):
        watch,target,missing=self.watch_fixture(); raw=target.read_bytes();target.unlink()
        other=self.folder/'other.json';other.write_bytes(raw);target.symlink_to(other)
        with self.assertRaisesRegex(ValueError,'symlink'):
            module.verify_watch_bytes(watch)


if __name__=='__main__':
    unittest.main()
