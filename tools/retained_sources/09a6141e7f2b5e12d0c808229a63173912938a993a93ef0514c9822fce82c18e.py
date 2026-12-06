"""Temporary CPU fixtures only; no actual run export/checkpoints/CUDA/services."""
import hashlib
import importlib.util
import json
from pathlib import Path
import stat
import unittest
from unittest import mock

HERE=Path(__file__).resolve().parent

def module(name,filename):
    spec=importlib.util.spec_from_file_location(name,HERE/filename)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value

m=module('export_shared06_under_test','export_final_evidence_shared06.py')
fixtures=module('export05_test_fixtures_for_shared06','test_export_final_evidence_recovery05.py')

class SharedExportFixture(fixtures.ExportFixture):
    # The31 inherited fixture tests still exercise the frozen exporter05 via
    # the parent class's explicit globals. Override inherited test discovery;
    # only explicit shared06 tests below are run in this subclass.
    def setUp(self):
        super().setUp()
        self.patchers=[]
    def tearDown(self):
        for patcher in reversed(self.patchers):patcher.stop()
        super().tearDown()
    def patch(self,name,value):
        patcher=mock.patch.object(m,name,value);patcher.start();self.patchers.append(patcher)
    def shared_complete(self):
        super().complete()
        old={}
        for name,value in [('registration.json',dict(original=True)),
                           ('status.json',dict(stage='stopped_with_evidence',error='preserved stop')),
                           ('failure.json',dict(error='KeyboardInterrupt(15)',traceback='synthetic retained stop'))]:
            path=self.audit/'wait_main_recovery05'/name;self.write(path,value)
            old[name]=hashlib.sha256(path.read_bytes()).hexdigest()
        (self.audit/'wait_main_recovery05/reviewed_main_exit.json').unlink()
        self.patch('OLD_WAITER_SHA256',old)
        for name in m.AMENDMENT_NAMES:self.write(self.audit/name,dict(fixture=name) if name.endswith('.json') else '# fixture source\n')
        self.write(self.audit/'OLD_WATCHER05_CLOSED_FOR_CAPACITY06.json',dict(source_pid_reaped=True,
            old_exit=dict(conflicts=[],modified_schedules=0,no_process_signals=True,
                exact_original_byte_restoration=True,restored=['one']),backups_verified=[dict(exact_restored=True)]))
        job=dict(version='tight_project_job_v1',operation='train',resource_root=str(self.run/'owners/main_train'),
            stages=[dict(entry='paired_frontend'),dict(entry='paired_rear_parallel')])
        self.write(self.audit/'proposed_main_train_shared06.json',job)
        self.write(self.run/'owners/main_train/project_job_started.json',dict(job=job,commands=[['a'],['b']]))
        self.write(self.run/'owners/main_train/project_complete.json',dict(stages=2))
        self.write(self.run/'session.json',dict(deadline=10000))
        sources={str(self.audit/name):hashlib.sha256((self.audit/name).read_bytes()).hexdigest() for name in m.AMENDMENT_NAMES}
        amendment=dict(version='paired_user_resource_shared_capacity06_v1',root=str(self.run),original_deadline=10000,
            old_watcher_exit_verified=True,old_waiter_stopped_with_evidence=True,no_main_prior_start=True,source_sha256=sources)
        self.write(self.audit/'SHARED_CAPACITY06_REGISTRATION.json',amendment)
        self.amendment_sha=hashlib.sha256((self.audit/'SHARED_CAPACITY06_REGISTRATION.json').read_bytes()).hexdigest()
        self.patch('AMENDMENT_SHA256',self.amendment_sha)
        self.write(self.audit/'driver_main_recovery05/shared_capacity06_binding.json',dict(amendment=amendment,amendment_sha256=self.amendment_sha))
        self.write(self.audit/'wait_main_shared06/registration.json',dict(amendment_sha256=self.amendment_sha,deadline=10000,
            frozen=dict(production_sha256=json.loads((self.run/'evaluation/test/registration.json').read_text())['source_sha256'])))
        self.write(self.audit/'wait_main_shared06/status.json',dict(stage='reviewed_main_closed',collection_retries=0))
        self.write(self.audit/'wait_main_shared06/reviewed_main_exit.json',dict(returncode=0,owned_helper_returned_after_cleanup=True))
        self.write(self.audit/'wait_main_shared06/reviewed_main_started.json',dict(command=['/usr/bin/python',str(self.audit/'run_main_shared06.py')]))
        self.write(self.audit/'wait_main_shared06/observed_collection_closure.json',dict(driver_exit=dict(returncode=0),
            owner_exit=dict(children_reaped=True),driver_status=dict(stage='collection_suffix_closed')))
        self.write(self.audit/'wait_main_shared06/validated_aggregate.json',dict(overwrite_attempts=0,
            summary=dict(opportunities=96,observable_pair_checks=dict(passed=47,unverified=1,failed=0,all_verified=False))))
        names=list(m.RECOVERY05_STAGE_NAMES);names.insert(2,'storage_gate')
        stages=[[name,[],name in m.GPU_STAGE_BUDGETS] for name in names]
        next(row for row in stages if row[0]=='train_four_components_parallel_rears')[1]=[
            '-m','outputs.diagnostics.tight_paired_dagger_20261122_01.parallel_rear_shared06','project','train','--job',str(self.audit/'proposed_main_train_shared06.json')]
        self.write(self.audit/'driver_main_recovery05/registration.json',dict(stages=stages))
        for name,(gpu,ram) in m.GPU_STAGE_BUDGETS.items():
            required=dict(gpu_free_mib=4096+gpu,ram_available_bytes=10*2**30+ram,disk_free_bytes=12*2**30)
            watch=dict(pid=500,errors=[],schedule_conflicts=[],resource_amendment='USER_RESOURCE_STEERING06.json',
                external_presence_pauses=False,external_gpu_processes=[dict(pid=900,vram_mib=1000)],external_test_python_processes=[dict(pid=901)])
            self.write(self.audit/'driver_main_recovery05'/(name+'_shared_capacity06_admission.json'),dict(utc=100,
                capacity=dict(ready=True,insufficient=[],external_process_presence_is_not_a_veto=True,required=required,
                    observed=dict(**required,utc=100,query_started_utc=99,gpu_util_percent=100)),
                watcher_status=watch,watcher=dict(external_presence_is_not_veto=True)))
        self.write(self.audit/'parallel_rear_shared06_runtime/admission.json',dict(parallel=True,
            registration_sha256=sources[str(self.audit/'parallel_rear_shared06_registration.json')]))
        self.write(self.audit/'parallel_rear_shared06_runtime/complete.json',dict(parallel=True,caches_serial=True,offline_serial=True))
        for directory,count in (('serial_caches',2),('rear_training',1),('serial_offline',1)):
            self.write(self.audit/'parallel_rear_shared06_runtime'/directory/'pipeline_events.json',
                [dict(role=role,stage=stage,pid=123) for role in 'AB' for stage in range(count)]
                +[dict(role=role,stage=stage,returncode=0) for role in 'AB' for stage in range(count)])
        for name in ('export_final_evidence_recovery05.py','export_final_evidence_shared06.py','test_export_final_evidence_shared06.py','extract_selected_ledgers_recovery05.py'):
            self.write(self.audit/name,(HERE/name).read_text())
        self.write(self.audit/'ROOT_EVIDENCE_TOOLS_REVIEW06.json',dict(status='cpu_review_passed_not_activated',
            source_sha256={name:hashlib.sha256((self.audit/name).read_bytes()).hexdigest() for name in (
                'export_final_evidence_recovery05.py','export_final_evidence_shared06.py','test_export_final_evidence_shared06.py','extract_selected_ledgers_recovery05.py')}))
        for name in ('EXPORT_SHARED06_REVIEW.md','EXPORT_SHARED06_REVIEW.json'):
            self.write(self.audit/name,'# synthetic review\n' if name.endswith('.md') else dict(status='fixture_review'))
    def shared_call(self,apply=False):
        return m.export(self.project,self.run,self.audit,self.assembly,self.dest,apply=apply,selected_ledgers=getattr(self,'ledgers',None))
    def change(self,path,updates):
        value=json.loads(path.read_text());value.update(updates);self.write(path,value)
    def test_shared06_dry_preserves_stopped05_and_raw_external(self):
        self.shared_complete();before={name:(self.audit/'wait_main_recovery05'/name).read_bytes() for name in m.OLD_WAITER_SHA256}
        result=self.shared_call();self.assertEqual(result['status'],'dry_inventory_ready')
        closure=result['gate']['actual_shared06_closure'];self.assertEqual(closure['shared06']['watcher_pid'],500)
        self.assertFalse(self.dest.parent.exists())
        names={row['source'] for row in result['files']}
        self.assertTrue({m.AUDIT_REL+'/wait_main_recovery05/'+name for name in before}<=names)
        self.assertTrue({m.AUDIT_REL+'/'+name for name in m.NEW_REQUIRED}<=names)
        for name,raw in before.items():self.assertEqual(raw,(self.audit/'wait_main_recovery05'/name).read_bytes())
    def test_shared06_apply_full_denominator_immutable_and_no_overwrite(self):
        self.shared_complete();result=self.shared_call(True)
        self.assertEqual(result['version'],'paired_lightweight_final_evidence_shared06_v1')
        self.assertEqual(result['gate']['outcomes'],256)
        for row in result['files']:
            path=self.dest/row['destination'];self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),row['sha256'])
            self.assertEqual(stat.S_IMODE(path.stat().st_mode),0o444)
        self.assertEqual(stat.S_IMODE(self.dest.stat().st_mode),0o555)
        with self.assertRaisesRegex(ValueError,'already exists'):self.shared_call(True)
    def test_shared06_pending_closure_fails_before_destination(self):
        self.shared_complete();self.change(self.audit/'wait_main_shared06/status.json',dict(stage='reviewed_main'))
        self.assertEqual(self.shared_call()['status'],'blocked')
        with self.assertRaises(ValueError):self.shared_call(True)
        self.assertFalse(self.dest.parent.exists())
    def test_shared06_same_attempt_failure_rejected(self):
        self.shared_complete();self.write(self.audit/'wait_main_shared06/failure.json',dict(error='failure'))
        with self.assertRaisesRegex(ValueError,'Failed main/waiter'):self.shared_call(True)
        self.assertFalse(self.dest.parent.exists())
    def test_shared06_each_new_required_receipt_missing_blocks(self):
        self.shared_complete()
        for name in m.NEW_REQUIRED:
            path=self.audit/name;raw=path.read_bytes();path.unlink()
            try:
                with self.subTest(name=name):
                    with self.assertRaises(ValueError):self.shared_call(True)
                    self.assertFalse(self.dest.parent.exists())
            finally:path.write_bytes(raw)
    def test_shared06_amendment_or_frozen_source_mutation_blocks(self):
        self.shared_complete()
        for name in ('SHARED_CAPACITY06_REGISTRATION.json','run_main_shared06.py','wait_main_recovery05/failure.json'):
            path=self.audit/name;raw=path.read_bytes();path.write_bytes(raw+b' ')
            try:
                with self.subTest(name=name):
                    with self.assertRaisesRegex(ValueError,'SHA mismatch'):self.shared_call(True)
                    self.assertFalse(self.dest.parent.exists())
            finally:path.write_bytes(raw)
    def test_shared06_waiter_binding_and_exact_main_command_checked(self):
        self.shared_complete()
        for name,changes in [('wait_main_shared06/registration.json',dict(amendment_sha256='0'*64)),
            ('wait_main_shared06/reviewed_main_started.json',dict(command=['python','wrong.py'])),
            ('wait_main_shared06/validated_aggregate.json',dict(overwrite_attempts=1)),
            ('wait_main_shared06/observed_collection_closure.json',dict(driver_exit=dict(returncode=1))),
            ('driver_main_recovery05/shared_capacity06_binding.json',dict(amendment_sha256='0'*64))]:
            path=self.audit/name;raw=path.read_bytes();self.change(path,changes)
            try:
                with self.subTest(name=name):
                    with self.assertRaises(ValueError):self.shared_call(True)
                    self.assertFalse(self.dest.parent.exists())
            finally:path.write_bytes(raw)
    def test_shared06_main_job_and_stage_order_checked(self):
        self.shared_complete();path=self.audit/'driver_main_recovery05/registration.json'
        value=json.loads(path.read_text());value['stages'].reverse();self.write(path,value)
        with self.assertRaisesRegex(ValueError,'stage order'):self.shared_call(True)
    def test_shared06_peak_budget_real_capacity_and_same_watcher_checked(self):
        self.shared_complete();name='driver_main_recovery05/evaluate_test_shared_capacity06_admission.json';path=self.audit/name
        mutations=[lambda v:v['capacity']['required'].update(gpu_free_mib=4096),
            lambda v:v['capacity']['observed'].update(gpu_free_mib=1),
            lambda v:v['capacity']['observed'].update(gpu_free_mib=float('nan')),
            lambda v:v['capacity']['observed'].update(utc=50),
            lambda v:v['watcher_status'].update(pid=501),
            lambda v:v['watcher_status'].update(errors=['error']),
            lambda v:v['watcher_status'].update(external_presence_pauses=True)]
        for change in mutations:
            raw=path.read_bytes();value=json.loads(raw);change(value);self.write(path,value)
            try:
                with self.subTest(value=value):
                    with self.assertRaises(ValueError):self.shared_call(True)
                    self.assertFalse(self.dest.parent.exists())
            finally:path.write_bytes(raw)
    def test_shared06_rear_runtime_missing_or_failed_child_blocks(self):
        self.shared_complete()
        path=self.audit/'parallel_rear_shared06_runtime/rear_training/pipeline_events.json'
        rows=json.loads(path.read_text());rows[-1]['returncode']=1;self.write(path,rows)
        with self.assertRaisesRegex(ValueError,'pipeline launch/exit'):self.shared_call(True)
        self.assertFalse(self.dest.parent.exists())
    def test_shared06_root_evidence_tool_sha_review_required(self):
        self.shared_complete();path=self.audit/'ROOT_EVIDENCE_TOOLS_REVIEW06.json'
        value=json.loads(path.read_text());value['source_sha256']['export_final_evidence_shared06.py']='0'*64;self.write(path,value)
        with self.assertRaisesRegex(ValueError,'Root reviewed'):self.shared_call(True)
    def test_shared06_original_science_and_selected_ledger_gates_unchanged(self):
        self.shared_complete();path=self.ledgers/'learning_A_frontend.json'
        self.change(path,dict(minimum_tick_steps=49));self.rebind_ledger(path.name)
        with self.assertRaisesRegex(ValueError,'exposure incomplete'):self.shared_call(True)
        self.assertFalse(self.dest.parent.exists())
    def test_shared06_payload_suffix_limits_and_escape_policy_preserved(self):
        self.assertEqual(m.base.MAX_FILE,16*1024**2);self.assertEqual(m.base.MAX_TOTAL,256*1024**2)
        for name in ('tensor.pt','raw.h5','frame.npz','state.pt.json','log.jsonl'):
            path=self.project/name;path.write_text('{}')
            with self.assertRaises(ValueError):m.base.inventory(self.project,[dict(source=name)])
    def test_shared06_gate_rechecked_before_destination(self):
        self.shared_complete();original=m.gate;calls=[0]
        def moving(*args):
            value=original(*args);calls[0]+=1
            if calls[0]>1:value['moved']=True
            return value
        with mock.patch.object(m,'gate',moving):
            with self.assertRaisesRegex(ValueError,'Final gate changed'):self.shared_call(True)
        self.assertFalse(self.dest.parent.exists())

# Use fixture helper methods without inheriting the old exporter05 test suite.
for _name in list(vars(fixtures.ExportFixture)):
    if _name.startswith('test_') and _name not in SharedExportFixture.__dict__:
        setattr(SharedExportFixture,_name,None)

if __name__=='__main__':unittest.main()
