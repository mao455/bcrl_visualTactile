#!/usr/bin/env python3
"""Inactive CPU-only shared06 evidence adapter; old exporter05 stays byte-exact.

No launch, CUDA, process query, payload read or export occurs on import. The
private base supplies the reviewed64/256 and eight-ledger gates and bounded
allowlist/copy policy. This adapter requires truthful06 closure and preserves
stopped05 receipts. Root owns final review, dry inventory and actual export.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import time

HERE=Path(__file__).resolve().parent
BASE_SHA256='56a8212ac5494a8ccda908fc390e926508d035694fb3a85a9ba0c7c410e89d6b'
AMENDMENT_SHA256='1d015c3bd2a9c85e0a1fd95778e31c9063fc3defb48e16c292b7ef7d1c89f35b'
BASE_PATH=HERE/'export_final_evidence_recovery05.py'
if hashlib.sha256(BASE_PATH.read_bytes()).hexdigest()!=BASE_SHA256:
    raise ValueError('Frozen exporter05 source differs')
_spec=importlib.util.spec_from_file_location('_paired_export05_private_shared06',BASE_PATH)
base=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)
PROJECT,RUN_REL,AUDIT_REL=base.PROJECT,base.RUN_REL,base.AUDIT_REL
require,stable_bytes,json_at=base.require,base.stable_bytes,base.json_at
RECOVERY05_STAGE_NAMES,CLOSED_OWNER_PATHS=base.RECOVERY05_STAGE_NAMES,base.CLOSED_OWNER_PATHS
RECOVERY05_REVIEW_NAMES=base.RECOVERY05_REVIEW_NAMES+('ROOT_EVIDENCE_TOOLS_REVIEW06.json',)
AMENDMENT_NAMES=('shared_capacity06.py','run_main_shared06.py','wait_main_shared06.py',
    'parallel_rear_shared06.py','test_shared_capacity06.py','test_parallel_rear_shared06.py',
    'parallel_rear_shared06_registration.json','proposed_main_train_shared06.json',
    'USER_RESOURCE_STEERING06.json','OLD_WATCHER05_CLOSED_FOR_CAPACITY06.json',
    'SHARED_CAPACITY06_REVIEW.json','PARALLEL_REAR_SHARED06_REVIEW.md')
OLD_WAITER_SHA256={
    'status.json':'d24a2529f0d224000f2b6286dda5ca9937b4d2f51f1189b7af6d3f24e49f10f8',
    'failure.json':'5ef6d4a62fe726a3de3e53b35da4f1bf57e0ab80febee8b91938de57eef724ce',
    'registration.json':'6d6b0d47415e28faf3ce6d113b365f616750cf5f3000074da17dc2eecfcbdb33',
}
GPU_STAGE_BUDGETS={
    'cache_own_observations':(2048,6*2**30),
    'train_four_components_parallel_rears':(14848,22*2**30),
    'evaluate_development':(11264,16*2**30),
    'summarize_development':(1024,2*2**30),
    'evaluate_test':(11264,16*2**30),
    'summarize_test':(1024,2*2**30),
    'audit_collection_cuda_noise_recovery05':(1024,2*2**30),
}
NEW_REQUIRED=(
    'SHARED_CAPACITY06_REGISTRATION.json','driver_main_recovery05/shared_capacity06_binding.json',
    'driver_main_recovery05/registration.json','wait_main_shared06/registration.json',
    'wait_main_shared06/status.json','wait_main_shared06/reviewed_main_started.json',
    'wait_main_shared06/reviewed_main_exit.json','wait_main_shared06/observed_collection_closure.json',
    'wait_main_shared06/validated_aggregate.json','ROOT_EVIDENCE_TOOLS_REVIEW06.json',
    'EXPORT_SHARED06_REVIEW.md','EXPORT_SHARED06_REVIEW.json',
    'parallel_rear_shared06_runtime/admission.json','parallel_rear_shared06_runtime/complete.json',
    'parallel_rear_shared06_runtime/serial_caches/pipeline_events.json',
    'parallel_rear_shared06_runtime/rear_training/pipeline_events.json',
    'parallel_rear_shared06_runtime/serial_offline/pipeline_events.json',
)+tuple('driver_main_recovery05/'+stage+'_shared_capacity06_admission.json' for stage in GPU_STAGE_BUDGETS)
NEW_OPTIONAL=(
    'wait_main_shared06/aggregate_and_publish_once_started.json',
    'wait_main_shared06/aggregate_and_publish_once_exit.json',
    'watch_shared_capacity06/resource_watch_v4_status.json',
    'watch_shared_capacity06/resource_watch_v4_exit.json',
    'PARALLEL_REAR_SHARED06_REVIEW.json',
    'SHARED_WATCHER06_SETUP_FAILURE.json',
    'SHARED_WAITER06_SETUP_FAILURE.json',
    'SHARED_WAITER06_SETUP_FAILURE02.json',
    'SHARED_CAPACITY06_REGISTRATION_prior_review_finalization.json',
    'unused_derived_cleanup06.json',
    'CLEANUP_REVIEW06.md','CLEANUP_REVIEW06.json',
    'leased_archive_shared06.py','test_leased_archive_shared06.py',
    'leased_archive_shared07.py','test_leased_archive_shared07.py',
    'ARCHIVE_SHARED06_PREPARE.json','ARCHIVE_SHARED06_ACTIVATION.json',
    'ARCHIVE_SHARED07_ACTIVATION.json',
    'leased_archive_shared06_allowlist.json','leased_archive_shared07_allowlist.json',
    'leased_archive_capacity01/failure.json','leased_archive_capacity01/complete.json',
    'leased_archive_capacity02/failure.json','leased_archive_capacity02/complete.json',
    'leased_archive_shared06/failure.json','leased_archive_shared06/complete.json',
    'leased_archive_shared07/failure.json','leased_archive_shared07/complete.json',
    'final_compute_shared06.py','test_final_compute_shared06.py',
    'FINAL_COMPUTE_SHARED06_REVIEW.json','COMPUTE_RECORD_SHARED06.json',
    'ROOT_EVIDENCE_TOOLS_REVIEW06_prior_optional_receipts.json',
    'EXPORT_SHARED06_ROOT_AMENDMENT_REVIEW.json',
    'final_compute_shared06_before_missing_owner_fix.py',
    'test_final_compute_shared06_before_missing_owner_fix.py',
    'FINAL_COMPUTE_SHARED06_REVIEW_before_missing_owner_fix.json',
    'FINAL_COMPUTE_SHARED06_INDEPENDENT_REVIEW.md',
    'FINAL_COMPUTE_SHARED06_INDEPENDENT_REVIEW.json',
    'FINAL_COMPUTE_SHARED06_CORRECTION.md','FINAL_COMPUTE_SHARED06_CORRECTION.json',
    'FINAL_COMPUTE_SHARED06_ROOT_CORRECTION_REVIEW.json',
    'export_final_evidence_shared06_before_compute_correction.py',
    'ROOT_EVIDENCE_TOOLS_REVIEW06_before_compute_correction.json',
    'EXPORT_SHARED06_COMPUTE_CORRECTION_REVIEW.json',
    'ARCHIVE_SHARED07_INDEPENDENT_REVIEW.md','ARCHIVE_SHARED07_INDEPENDENT_REVIEW.json',
    'HANDOFF_REPORT_AUDIT.md','HANDOFF_REPORT_AUDIT.json',
)
# Only this private module instance is adapted; no source or runtime receipt is
# redirected, rewritten or manufactured. Historical05 files remain optional in
# the old allowlist and become mandatory retained evidence below.
base.RECOVERY05_AUDIT_RECEIPTS=tuple(name.replace('wait_main_recovery05/','wait_main_shared06/')
    for name in base.RECOVERY05_AUDIT_RECEIPTS)
base.RECOVERY05_WAIT_METADATA=tuple(name.replace('wait_main_recovery05/','wait_main_shared06/')
    for name in base.RECOVERY05_WAIT_METADATA)

def common_closed_receipt_gate(project, run, audit):
    """Bind actual closed metadata only; never inspect tensors or rerun audits."""
    bindings = {}
    def receipt(path):
        relative = str(path.relative_to(project))
        require(path.is_file(), 'Missing required final receipt: '+relative)
        raw = stable_bytes(project, relative)
        bindings[relative] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)
    for directory in (audit/'driver_main_recovery05', audit/'wait_main_shared06'):
        require(not (directory/'failure.json').exists(), 'Failed main/waiter attempt cannot close export: '+str(directory))
    for name in RECOVERY05_REVIEW_NAMES:
        path = audit/name
        relative = str(path.relative_to(project))
        require(path.is_file(), 'Missing required final receipt: '+relative)
        bindings[relative] = hashlib.sha256(stable_bytes(project,relative)).hexdigest()
    main = receipt(audit/'driver_main_recovery05/status.json')
    require(main.get('stage') == 'main_stages_complete'
            and main.get('training_or_evaluation_reruns') == 0, 'Actual recovery05 main must be closed')
    waiter = receipt(audit/'wait_main_shared06/status.json')
    require(waiter.get('stage') == 'reviewed_main_closed'
            and waiter.get('collection_retries') == 0, 'Actual shared06 waiter must be closed')
    exit_row = receipt(audit/'wait_main_shared06/reviewed_main_exit.json')
    require(type(exit_row.get('returncode')) is int and exit_row['returncode'] == 0
            and exit_row.get('owned_helper_returned_after_cleanup') is True,
            'Actual reviewed main exit/cleanup required')
    require(receipt(audit/'driver_main_recovery05/storage_gate.json').get('ready') is True,
            'Actual final storage admission required')
    for stage in RECOVERY05_STAGE_NAMES:
        row = receipt(run/'cycle_logs'/(stage+'_exit.json'))
        require(type(row.get('returncode')) is int and row['returncode'] == 0,
                'Actual recovery05 stage did not close successfully: '+stage)
    for relative in CLOSED_OWNER_PATHS:
        owner = run/relative
        require(not (owner/'project_failure.json').exists(), 'Failed final owner: '+relative)
        started = receipt(owner/'project_job_started.json')
        complete = receipt(owner/'project_complete.json')
        closed = receipt(owner/'project_exit.json')
        stages = started.get('job', {}).get('stages')
        commands = started.get('commands')
        require(isinstance(stages,list) and bool(stages) and isinstance(commands,list)
                and type(complete.get('stages')) is int
                and complete['stages'] == len(stages) == len(commands)
                and Path(started['job'].get('resource_root','')).resolve() == owner.resolve()
                and closed.get('children_reaped') is True,
                'Final owner completion/registered job/cleanup differs: '+relative)
    integrity = receipt(audit/'collection_integrity_recovery05_actual01/integrity.json')
    observed = dict(passed=47,unverified=1,failed=0,all_verified=False)
    require(integrity.get('version') == 'paired_collection_integrity_recovery05_v1'
            and integrity.get('passed') is True and integrity.get('opportunities') == 96
            and integrity.get('paired_opportunities') == 48
            and integrity.get('observable_pair_checks') == observed
            and integrity.get('full48_observed_initial_states_verified') is False
            and integrity.get('cuda_initialized') is False and integrity.get('read_only_inputs') is True,
            'Actual recovery05 integrity audit did not pass')
    noise_sets = []
    for relative, cuda in (
        ('collection_integrity_recovery05_actual01/noise_audit.json',False),
        ('collection_noise_recovery05_actual01/noise_audit.json',True),
    ):
        noise = receipt(audit/relative)
        rows, unavailable, pairs = (noise.get(k) for k in ('rows','unavailable','pairs'))
        require(isinstance(rows,list) and isinstance(unavailable,list) and isinstance(pairs,list),
                'Actual recovery05 noise audit populations missing')
        certified = {r.get('case') for r in rows}; absent = {r.get('case') for r in unavailable}
        require(noise.get('version') == 'paired_collection_native_noise_recovery05_v1'
                and noise.get('assignments') == 96 and noise.get('paired_assignments') == 48
                and noise.get('observable_pair_checks') == observed
                and noise.get('sampler_seed') == 7091 and noise.get('per_native_plan_draw_shape') == [1,24,29]
                and noise.get('commit_control_ticks') == 12 and noise.get('cuda_used') is cuda
                and noise.get('cpu_receipt_checks_passed') == len(rows)
                and noise.get('uncertified_execution_endpoints') == len(unavailable)
                and len(rows)+len(unavailable) == 96 and len(pairs) == 48
                and len(certified) == len(rows) and len(absent) == len(unavailable)
                and not certified&absent and None not in certified|absent
                and all(r.get('retained_in_denominator') is True for r in unavailable)
                and noise.get('all96_execution_endpoints_certified') is (not unavailable)
                and noise.get('exact_cuda_full_endpoint_checks') == (len(rows) if cuda else 0)
                and noise.get('student_prefix_cuda_reconstructed') == (len(rows) if cuda else 0)
                and noise.get('observed_takeover_rng_states') == 0
                and noise.get('independent_observed_takeover_rng_claim') is False,
                'Actual recovery05 noise audit certification differs: '+relative)
        noise_sets.append((certified,absent))
    require(noise_sets[0] == noise_sets[1], 'CPU/CUDA recovery05 audited case populations differ')
    return {'status':'closed','receipt_sha256':bindings,
            'scope':'Actual fixed-path final receipts; software failures and the unverified initial pair remain explicit'}


def finite_nonnegative(value):
    return not isinstance(value,bool) and isinstance(value,(int,float)) and math.isfinite(value) and value>=0


def shared06_receipt_gate(project,run,audit):
    bindings={}
    def record(path,expected=None,*,as_json=True):
        relative=str(path.relative_to(project))
        raw=stable_bytes(project,relative);digest=hashlib.sha256(raw).hexdigest()
        require(expected in (None,digest),'Frozen shared06 receipt/source SHA mismatch: '+relative)
        bindings[relative]=digest
        return json.loads(raw) if as_json else raw
    record(audit/'export_final_evidence_recovery05.py',BASE_SHA256,as_json=False)
    amendment=record(audit/'SHARED_CAPACITY06_REGISTRATION.json',AMENDMENT_SHA256)
    session=record(run/'session.json')
    require(amendment.get('version')=='paired_user_resource_shared_capacity06_v1'
        and Path(amendment.get('root','')).resolve()==run.resolve()
        and amendment.get('original_deadline')==session.get('deadline')
        and all(amendment.get(k) is True for k in ('old_watcher_exit_verified',
            'old_waiter_stopped_with_evidence','no_main_prior_start')),'Frozen shared06 resource amendment differs')
    sources=amendment.get('source_sha256',{})
    expected_paths={str(audit/name) for name in AMENDMENT_NAMES}
    require(isinstance(sources,dict) and set(sources)==expected_paths,
        'Exact shared06 frozen source/job/registration set required')
    for path,digest in sources.items():
        require(isinstance(digest,str) and len(digest)==64,'Invalid shared06 frozen SHA')
        record(Path(path),digest,as_json=False)
    old=record(audit/'OLD_WATCHER05_CLOSED_FOR_CAPACITY06.json')
    exited=old.get('old_exit',{})
    require(old.get('source_pid_reaped') is True and exited.get('conflicts')==[]
        and exited.get('modified_schedules')==0 and exited.get('no_process_signals') is True
        and exited.get('exact_original_byte_restoration') is True
        and isinstance(exited.get('restored'),list)
        and bool(old.get('backups_verified'))
        and all(r.get('exact_restored') is True for r in old['backups_verified']),
        'Old watcher05 exact restore/reaped receipt required')
    for name,digest in OLD_WAITER_SHA256.items():
        value=record(audit/'wait_main_recovery05'/name,digest)
        if name=='status.json':require(value.get('stage')=='stopped_with_evidence',
            'Preserve truthful stopped waiter05')
    binding=record(audit/'driver_main_recovery05/shared_capacity06_binding.json')
    require(binding.get('amendment_sha256')==AMENDMENT_SHA256 and binding.get('amendment')==amendment,
        'Actual main06 resource amendment binding differs')
    waiter=record(audit/'wait_main_shared06/registration.json')
    require(waiter.get('amendment_sha256')==AMENDMENT_SHA256
        and waiter.get('deadline')==session['deadline'],'Actual waiter06 amendment/deadline binding differs')
    final=record(run/'evaluation/test/registration.json')
    require(waiter.get('frozen',{}).get('production_sha256')==final.get('source_sha256'),
        'Actual waiter06/final evaluation production identity differs')
    started=record(audit/'wait_main_shared06/reviewed_main_started.json')
    command=started.get('command',[])
    require(isinstance(command,list) and len(command)==2
        and Path(command[0]).name.startswith('python')
        and Path(command[1]).resolve()==(audit/'run_main_shared06.py').resolve(),
        'Actual waiter06 must launch exact main06')
    closure=record(audit/'wait_main_shared06/observed_collection_closure.json')
    require(closure.get('driver_exit',{}).get('returncode')==0
        and closure.get('owner_exit',{}).get('children_reaped') is True
        and closure.get('driver_status',{}).get('stage')=='collection_suffix_closed',
        'Actual waiter06 exact collection closure required')
    aggregate=record(audit/'wait_main_shared06/validated_aggregate.json')
    observed=dict(passed=47,unverified=1,failed=0,all_verified=False)
    require(aggregate.get('overwrite_attempts')==0
        and aggregate.get('summary',{}).get('opportunities')==96
        and aggregate['summary'].get('observable_pair_checks')==observed,
        'Actual waiter06 truthful aggregate96/47+1 required')
    main=record(audit/'driver_main_recovery05/registration.json')
    stages=main.get('stages',[])
    expected_names=list(RECOVERY05_STAGE_NAMES);expected_names.insert(2,'storage_gate')
    require(isinstance(stages,list) and [r[0] for r in stages]==expected_names,
        'Actual shared06 original main stage order differs')
    train=next(r for r in stages if r[0]=='train_four_components_parallel_rears')
    require(train[1]==['-m','outputs.diagnostics.tight_paired_dagger_20261122_01.parallel_rear_shared06',
        'project','train','--job',str(audit/'proposed_main_train_shared06.json')] and train[2] is True,
        'Actual shared06 main rear job identity differs')
    owner=record(run/'owners/main_train/project_job_started.json')
    require(owner.get('job')==record(audit/'proposed_main_train_shared06.json'),
        'Actual main_train owner is not registered shared06 job')
    watcher_pid=None
    for stage,(gpu,ram) in GPU_STAGE_BUDGETS.items():
        value=record(audit/'driver_main_recovery05'/(stage+'_shared_capacity06_admission.json'))
        decision=value.get('capacity',{});required=decision.get('required',{});measured=decision.get('observed',{})
        require(decision.get('ready') is True and decision.get('insufficient')==[]
            and decision.get('external_process_presence_is_not_a_veto') is True
            and required==dict(gpu_free_mib=4096+gpu,ram_available_bytes=10*2**30+ram,disk_free_bytes=12*2**30)
            and all(finite_nonnegative(measured.get(k)) and measured[k]>=minimum for k,minimum in required.items()),
            'Actual shared06 peak/reserve admission differs: '+stage)
        require(all(finite_nonnegative(measured.get(k)) for k in ('utc','query_started_utc'))
            and 0<=measured['utc']-measured['query_started_utc']<12
            and finite_nonnegative(value.get('utc')) and -2<=value['utc']-measured['utc']<3,
            'Actual shared06 capacity sample stale or invalid: '+stage)
        watch=value.get('watcher_status',{});startup=value.get('watcher',{})
        pid=watch.get('pid')
        require(type(pid) is int and pid>0 and (watcher_pid is None or pid==watcher_pid)
            and watch.get('errors')==[] and watch.get('schedule_conflicts')==[]
            and watch.get('resource_amendment')=='USER_RESOURCE_STEERING06.json'
            and watch.get('external_presence_pauses') is False
            and startup.get('external_presence_is_not_veto') is True
            and isinstance(watch.get('external_gpu_processes'),list)
            and isinstance(watch.get('external_test_python_processes'),list),
            'Actual shared06 watcher identity/errors differ: '+stage)
        watcher_pid=pid
    runtime=audit/'parallel_rear_shared06_runtime'
    rear_admission=record(runtime/'admission.json');rear_complete=record(runtime/'complete.json')
    require(type(rear_admission.get('parallel')) is bool
        and rear_complete.get('parallel') is rear_admission['parallel']
        and rear_complete.get('caches_serial') is True and rear_complete.get('offline_serial') is True
        and rear_admission.get('registration_sha256')==sources[str(audit/'parallel_rear_shared06_registration.json')],
        'Actual shared06 rear concurrency/registration closure differs')
    for directory,count in (('serial_caches',2),('rear_training',1),('serial_offline',1)):
        events=record(runtime/directory/'pipeline_events.json')
        require(isinstance(events,list),'Actual shared06 pipeline events missing')
        launched=[row for row in events if 'pid' in row];exits=[row for row in events if 'returncode' in row]
        expected={(role,stage) for role in 'AB' for stage in range(count)}
        require(len(launched)==len(exits)==len(expected)
            and {(r.get('role'),r.get('stage')) for r in launched}==expected
            and {(r.get('role'),r.get('stage')) for r in exits}==expected
            and all(type(r.get('returncode')) is int and r['returncode']==0 for r in exits),
            'Actual shared06 pipeline launch/exit population differs: '+directory)
    review=record(audit/'ROOT_EVIDENCE_TOOLS_REVIEW06.json')
    require(review.get('status') in ('cpu_review_passed_not_activated','cpu_review_passed'),
        'Root review of shared06 evidence tools required')
    required_tools=('export_final_evidence_shared06.py','test_export_final_evidence_shared06.py',
        'export_final_evidence_recovery05.py','extract_selected_ledgers_recovery05.py')
    reviewed=review.get('source_sha256',{})
    for name in required_tools:
        digest=hashlib.sha256(record(audit/name,as_json=False)).hexdigest()
        require(reviewed.get(name)==digest,'Root reviewed evidence source SHA differs: '+name)
    for name in ('EXPORT_SHARED06_REVIEW.md','EXPORT_SHARED06_REVIEW.json'):
        record(audit/name,as_json=False)
    return dict(status='closed',version='shared_capacity06_actual_receipts_v1',
        amendment_sha256=AMENDMENT_SHA256,watcher_pid=watcher_pid,receipt_sha256=bindings,
        old_waiter05='stopped_with_evidence, original status/failure/registration bytes retained',
        watcher_claim='Frozen capacity06 source and all seven actual main-stage admissions bind the same watcher PID; mutable latest status is an optional snapshot, not closure proof')


def closed_receipt_gate(project,run,audit):
    common=common_closed_receipt_gate(project,run,audit)
    amended=shared06_receipt_gate(project,run,audit)
    return dict(status='closed',original_science_receipts=common,shared06=amended,
        scope='Actual shared06 final closure, unchanged scientific/audit gates, truthful stopped05 evidence')


base.closed_receipt_gate=closed_receipt_gate
ORIGINAL_ALLOWLIST=base.allowlist

def allowlist(project,run,audit,assembly):
    entries={row['source']:row for row in ORIGINAL_ALLOWLIST(project,run,audit,assembly)}
    def add(name,category,expected=None,required=False):
        path=audit/name;relative=str(path.relative_to(project))
        require(not required or path.is_file(),'Missing required shared06 evidence: '+relative)
        if path.is_file():entries[relative]=dict(source=relative,category=category,expected_sha256=expected)
    for name in NEW_REQUIRED:add(name,'actual_shared06_binding_and_closure',required=True)
    for name in NEW_OPTIONAL:add(name,'shared06_runtime_metadata_snapshot')
    for name in OLD_WAITER_SHA256:add('wait_main_recovery05/'+name,'preserved_stopped05_receipt',OLD_WAITER_SHA256[name],True)
    amendment=json_at(project,str((audit/'SHARED_CAPACITY06_REGISTRATION.json').relative_to(project)))
    for path,digest in amendment['source_sha256'].items():
        add(Path(path).name,'frozen_shared06_source_or_registration',digest,True)
    for name in ('export_final_evidence_shared06.py','test_export_final_evidence_shared06.py'):
        add(name,'shared06_exporter_source_and_tests',required=True)
    return [entries[key] for key in sorted(entries)]


def gate(project,run,assembly):
    value=base.gate(project,run,assembly)
    value['actual_shared06_closure']=value.pop('actual_recovery05_closure')
    return value


def export(project,run,audit,assembly,destination,*,apply=False,selected_ledgers=None):
    project=project.resolve();run=run.resolve();audit=audit.resolve();assembly=assembly.resolve()
    for path in (run,audit,assembly):require(path.is_relative_to(project),'Input root outside project')
    require(assembly.is_relative_to(audit) and assembly!=audit,'Assembly must be a child of this AUDIT')
    try:
        final_gate=gate(project,run,assembly)
        extracted=base.selected_ledger_gate(project,audit,assembly,selected_ledgers)
    except (ValueError,OSError,KeyError,TypeError,IndexError,StopIteration) as exc:
        if apply:raise ValueError('Export blocked before destination creation: '+str(exc)) from exc
        return dict(status='blocked',reason=str(exc),destination_created=False,copied_files=0)
    entries=allowlist(project,run,audit,assembly)+extracted['files']
    view=base.inventory(project,entries)
    if not apply:return dict(status='dry_inventory_ready',gate=final_gate,
        selected_ledger_gate={k:v for k,v in extracted.items() if k!='files'},
        **view,destination_created=False,copied_files=0)
    require(destination is not None,'Explicit destination required for actual export')
    destination=Path(destination);evidence=(project/'research_docs/evidence').resolve()
    require(destination.is_absolute(),'Absolute destination required')
    require(destination.parent.resolve()==evidence and destination.name not in ('.','..'),
        'New direct research_docs/evidence child required')
    require(not destination.exists() and not destination.is_symlink(),'Immutable destination already exists')
    payloads=[]
    for entry in view['files']:
        raw=stable_bytes(project,entry['source']);digest=hashlib.sha256(raw).hexdigest()
        require(entry.get('expected_sha256') in (None,digest),'Frozen source SHA mismatch: '+entry['source'])
        payloads.append((entry,raw,digest))
    require(sum(len(raw) for _,raw,_ in payloads)<=base.MAX_TOTAL,'Combined256MiB changed during preparation')
    require(gate(project,run,assembly)==final_gate,'Final gate changed during export preparation')
    require(base.selected_ledger_gate(project,audit,assembly,selected_ledgers)==extracted,
        'Selected ledger gate changed during export preparation')
    manifest=[dict(source=entry['source'],destination='files/'+entry['source'],bytes=len(raw),
        sha256=digest,category=entry['category'],registered_sha256=entry.get('expected_sha256'),
        identity_scope=entry.get('identity_scope')) for entry,raw,digest in payloads]
    result=dict(version='paired_lightweight_final_evidence_shared06_v1',created_utc=time.time(),
        status='export_complete',gate=final_gate,selected_ledger_gate={k:v for k,v in extracted.items() if k!='files'},
        files=manifest,total_bytes=sum(row['bytes'] for row in manifest),file_count=len(manifest),
        excluded='Raw HDF5, visual/features/cache, model and RNG tensors, pickle/npz, videos and general logs remain local; failures and historical baselines preserved',
        source_relative_project=str(project),immutable_destination=str(destination))
    readme='# 配对DAgger轻量终态证据（资源修订06）\n\nMANIFEST.json登记逐文件SHA与字节数。全部64初态、256结果保留，包括软件未完成；旧waiter05停止证据原样保留。资源修订及实际waiter06闭合独立核验。DRAFT_REPORT仍需root科学审阅。大载荷、权重、缓存和视频留本机。\n'
    require(result['total_bytes']+len((json.dumps(result,ensure_ascii=False,indent=2)+'\n').encode())+len(readme.encode())<=base.MAX_TOTAL,
        'Combined256MiB includes MANIFEST and README')
    evidence.mkdir(parents=True,exist_ok=True);destination.mkdir(exist_ok=False)
    for entry,raw,digest in payloads:
        target=destination/'files'/entry['source'];target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('xb') as stream:stream.write(raw)
        target.chmod(0o444)
    with (destination/'MANIFEST.json').open('x') as stream:
        json.dump(result,stream,ensure_ascii=False,indent=2);stream.write('\n')
    (destination/'MANIFEST.json').chmod(0o444)
    with (destination/'README.md').open('x') as stream:stream.write(readme)
    (destination/'README.md').chmod(0o444)
    directories={destination}
    for item in manifest:
        path=(destination/item['destination']).parent
        while path!=destination:directories.add(path);path=path.parent
    for path in sorted(directories,key=lambda path:len(path.parts),reverse=True):path.chmod(0o555)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,default=PROJECT)
    parser.add_argument('--assembly',type=Path,required=True)
    parser.add_argument('--destination',type=Path)
    parser.add_argument('--selected-ledgers',type=Path)
    parser.add_argument('--apply',action='store_true')
    args=parser.parse_args();project=args.project.resolve()
    print(json.dumps(export(project,project/RUN_REL,project/AUDIT_REL,args.assembly,args.destination,
        apply=args.apply,selected_ledgers=args.selected_ledgers),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
