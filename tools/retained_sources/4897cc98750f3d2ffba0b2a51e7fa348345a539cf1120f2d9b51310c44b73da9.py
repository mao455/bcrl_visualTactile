"""Inactive metadata-gated hardlink proposal for closed main DP60 aliases.

Default validates/prints a prepared plan only. Actual replacement requires an
explicit root-reviewed plan/code SHA, closed owners, absent final stat bindings,
unchanged preflight-certified inode metadata and four exclusive kernel leases.
No checkpoint payload is read; only existing real SHA proof is reused.
"""
from __future__ import annotations
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import stat
import time
import uuid

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[2]
ROOT=PROJECT/'outputs/visuotactile/run/tight_paired_dagger_20261122_01'
VERSION='closed_main_dp_hardlink08_v1'
PLAN_NAME='CLOSED_MAIN_DP_DEDUP08_REVIEW.json'


def require(value,message):
    if not value:raise ValueError(message)


def small_bytes(path):
    path=Path(path);before=path.stat()
    require(stat.S_ISREG(before.st_mode) and before.st_size<=16*2**20,'Only bounded metadata/source reads allowed')
    raw=path.read_bytes();after=path.stat()
    require(identity(before)==identity(after) and len(raw)==before.st_size,'Small evidence changed during read')
    return raw


def digest_small(path):return hashlib.sha256(small_bytes(path)).hexdigest()
def read(path):return json.loads(small_bytes(path))


def identity(value):
    return dict(dev=value.st_dev,ino=value.st_ino,size=value.st_size,nlink=value.st_nlink,
        mtime_ns=value.st_mtime_ns,ctime_ns=value.st_ctime_ns,allocated_bytes=value.st_blocks*512)


def checkpoint_stat(path):
    path=Path(path);require(not path.is_symlink(),'Checkpoint alias must be a regular non-symlink')
    value=path.stat();require(stat.S_ISREG(value.st_mode),'Nonregular checkpoint')
    return identity(value)


def forbidden_stat_bindings(audit):
    paths=[audit/'FINAL_RECOVERY07_BINDINGS.json',audit/'ROOT_EVIDENCE_TOOLS_REVIEW07.json']
    for directory in audit.iterdir():
        if directory.is_dir() and directory.name.startswith('selected'):
            paths.extend((directory/'extraction_status.json',directory/'selected_ledger_summary.json'))
    return [str(p) for p in paths if p.exists()]


def closed_training_owners(root):
    result={}
    for directory in sorted((root/'owners').iterdir()):
        if not directory.is_dir() or not directory.name.startswith(('main_train','backend')):continue
        started=directory/'project_job_started.json';exited=directory/'project_exit.json'
        if not started.exists():
            require(not (directory/'session.json').exists(),'Prepared backend/main owner may start; coordinate its lifecycle first')
            continue
        require(exited.exists(),'Active or unknown main/backend owner blocks alias changes: '+str(directory))
        row=read(exited);require(row.get('children_reaped') is True,'Unreaped owner blocks alias changes')
        result[str(directory)]=dict(exit_sha256=digest_small(exited),exit=row)
    for name in ('main_train','backend_recovery07'):
        require(str(root/'owners'/name) in result,'Required original/main07 owner closure missing')
    return result


def proof_rows(root,audit):
    registry_path=audit/'BACKEND_RECOVERY07_REGISTRATION.json'
    preflight_path=audit/'BACKEND_RECOVERY07_ROOT_PREFLIGHT.json'
    registry,preflight=read(registry_path),read(preflight_path)
    require(preflight.get('payload_sha_verified') is True
        and preflight.get('registry_sha256')==digest_small(registry_path)
        and preflight.get('driver_sha256')==digest_small(audit/'run_backend_recovery07.py')
        and preflight.get('preserved_dp')==registry.get('preserved_dp'),'Real root SHA preflight/registry/source proof differs')
    require(Path(registry['root']).resolve()==root and registry['original_deadline']==read(root/'session.json')['deadline'],
            'Exact main root/original finite deadline required')
    rows=[]
    for role in 'AB':
        directory=root/'learning'/role/'training';row=registry['preserved_dp'][role]
        deployment=read(directory/'deployment.json');finished=read(directory/'finished.json')
        require(deployment.get('epoch')==finished.get('epochs')==60
            and deployment.get('update')==finished.get('updates')==10200 and finished.get('complete') is True
            and deployment.get('selection')=='preregistered_epoch60_only'
            and deployment.get('validation_used_for_selection') is False
            and deployment.get('checkpoint_sha256')==deployment.get('final_sha256')==row['checkpoint_sha256']
            and digest_small(directory/'deployment.json')==row['deployment_sha256']
            and digest_small(directory/'finished.json')==row['finished_sha256'],'Completed DP60 deployment proof differs')
        best,last=directory/'best.pt',directory/'last.pt';a,b=checkpoint_stat(best),checkpoint_stat(last)
        require(row['checkpoints']==[str(best),str(last)] and a['dev']==b['dev']
            and a['ino']!=b['ino'] and a['size']==b['size'] and a['nlink']==b['nlink']==1,
            'Exactly two distinct single-link identical-size registered aliases required')
        # The root actually hashed both files. Stable ctime before that real pass
        # excludes later content/link/metadata changes under normal local FS time.
        cutoff=int(preflight['utc']*1e9)
        require(all(v[k]<=cutoff for v in (a,b) for k in ('ctime_ns','mtime_ns')),
                'Checkpoint changed after root content preflight; new real SHA verification required')
        rows.append(dict(role=role,best=str(best),last=str(last),before_best=a,before_last=b,
            checkpoint_sha256=row['checkpoint_sha256'],epoch=60,updates=10200,
            potential_reclaimed_allocated_bytes=b['allocated_bytes'],
            content_proof='Actual BACKEND_RECOVERY07_ROOT_PREFLIGHT SHA verification of both paths plus unchanged ctime/mtime predating that pass; stat alone never establishes content SHA'))
    return rows,dict(registry_path=str(registry_path),registry_sha256=digest_small(registry_path),
        preflight_path=str(preflight_path),preflight_sha256=digest_small(preflight_path),preflight_utc=preflight['utc'])


def validate_plan(plan,root=ROOT,audit=HERE):
    root,audit=Path(root).resolve(),Path(audit).resolve()
    require(plan.get('version')==VERSION and plan.get('root')==str(root) and plan.get('audit')==str(audit),'Exact allowlisted08 plan required')
    require(plan.get('source_sha256')==digest_small(__file__),'Prepared dedup code changed')
    require(not forbidden_stat_bindings(audit),'Existing final/stat extraction binding blocks inode link metadata changes')
    require(time.time()<plan['deadline']==read(root/'session.json')['deadline'],'Original finite deadline expired/changed')
    require(not any(p.exists() for p in (root/'STOP',root/'STOP_CYCLE',root/'learning/STOP',audit/'STOP_CLOSED_MAIN_DP_DEDUP08')),'Explicit STOP blocks dedup')
    rows,proof=proof_rows(root,audit)
    require(rows==plan['rows'] and proof==plan['sha_proof'],'Prepared payload proof/stat identity changed')
    owners=closed_training_owners(root)
    require(owners==plan['closed_training_owners'],'Training owner lifecycle changed; prepare a new review before replacement')
    return rows


@contextlib.contextmanager
def exclusive_sources(paths):
    """No payload reads; refuse existing readers, abort on new opener requests."""
    previous=signal.getsignal(signal.SIGIO);broken=[];fds=[]
    def requested(signum,frame):broken.append(True)
    signal.signal(signal.SIGIO,requested)
    try:
        for path in paths:
            fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
            try:
                fcntl.fcntl(fd,fcntl.F_SETOWN,os.getpid())
                fcntl.fcntl(fd,fcntl.F_SETLEASE,fcntl.F_WRLCK)
            except BaseException:
                os.close(fd);raise
            fds.append(fd)
        def check():
            require(not broken and all(fcntl.fcntl(fd,fcntl.F_GETLEASE)==fcntl.F_WRLCK for fd in fds),
                    'Reader requested an exclusive leased checkpoint; no further replacement')
        check();yield fds,check
    finally:
        for fd in reversed(fds):
            try:fcntl.fcntl(fd,fcntl.F_SETLEASE,fcntl.F_UNLCK)
            finally:os.close(fd)
        signal.signal(signal.SIGIO,previous)


def fsync_dir(path):
    fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)


def replace_alias(row,lease_check):
    """Only last pathname is atomically replaced; best inode/bytes remain."""
    best,last=Path(row['best']),Path(row['last']);temporary=last.with_name('last.pt.hardlink08-'+uuid.uuid4().hex+'.partial')
    require(checkpoint_stat(best)==row['before_best'] and checkpoint_stat(last)==row['before_last'],
            'Source/alias changed before replacement')
    lease_check()
    try:
        os.link(best,temporary,follow_symlinks=False)
        lease_check()
        os.replace(temporary,last);fsync_dir(last.parent)
        a,b=checkpoint_stat(best),checkpoint_stat(last)
        require(all(a[k]==row['before_best'][k] for k in ('dev','ino','size','mtime_ns'))
            and a==b and a['nlink']==2,'Best inode/data identity or final alias changed')
        return dict(role=row['role'],retained_best_inode=True,only_last_path_replaced=True,
            before_best=row['before_best'],before_last=row['before_last'],after_best=a,after_last=b,
            checkpoint_sha256=row['checkpoint_sha256'],content_bytes_rewritten=0,checkpoint_payload_reads=0,
            potential_reclaimed_after_lease_close_bytes=row['potential_reclaimed_allocated_bytes'],utc=time.time())
    finally:
        if temporary.exists():temporary.unlink()


def exclusive_json(path,payload):
    with Path(path).open('x') as stream:json.dump(payload,stream,indent=2,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())


def apply(plan_path,review_path,output,root=ROOT,audit=HERE):
    plan_path,review_path,output=(Path(p).resolve() for p in (plan_path,review_path,output))
    root,audit=Path(root).resolve(),Path(audit).resolve()
    require(plan_path==audit/PLAN_NAME and review_path.is_relative_to(audit) and output.is_relative_to(audit)
        and not output.exists(),'Only exact reviewed plan and NEW AUDIT output allowed')
    review,plan=read(review_path),read(plan_path)
    require(review.get('status')=='root_review_passed_apply_authorized'
        and review.get('plan_sha256')==digest_small(plan_path)
        and review.get('source_sha256')==digest_small(__file__),'Root-reviewed plan/source authorization required')
    rows=validate_plan(plan,root,audit);completed=[];result=dict(version=VERSION,started_utc=time.time(),
        plan_sha256=digest_small(plan_path),review_sha256=digest_small(review_path),rows=completed,
        checkpoint_payload_reads=0,source_or_model_bytes_rewritten=0)
    try:
        # A future opener can cause a brief lease wait; guard is short and aborts
        # immediately on SIGIO. This does not promise zero process interference.
        with exclusive_sources([row[key] for row in rows for key in ('best','last')]) as (fds,check):
            for row,fd_best,fd_last in zip(rows,fds[::2],fds[1::2]):
                require(identity(os.fstat(fd_best))==row['before_best']
                    and identity(os.fstat(fd_last))==row['before_last'],'Lease acquisition changed identity')
            validate_plan(plan,root,audit);check()
            for row in rows:
                completed.append(replace_alias(row,check))
                exclusive_json(output.with_name(output.stem+'_'+row['role']+'.json'),completed[-1])
        result.update(status='completed',all_leases_closed=True,utc=time.time(),
            total_potential_reclaimed_allocated_bytes=sum(row['potential_reclaimed_after_lease_close_bytes'] for row in completed),
            limitation='Best inode bytes and all original paths retained; best ctime/nlink necessarily change. Exact SHA proof is inherited from the real root preflight and unchanged pre-apply metadata; later final stat bindings must be created after this transaction. Not a new payload hash pass.')
    except BaseException as exc:
        result.update(status='failed_with_prior_completed_rows_preserved',error=repr(exc),utc=time.time())
        exclusive_json(output,result);raise
    exclusive_json(output,result);return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=HERE/PLAN_NAME)
    parser.add_argument('--review',type=Path);parser.add_argument('--output',type=Path)
    parser.add_argument('--apply',action='store_true')
    args=parser.parse_args()
    if args.apply:
        require(args.review is not None and args.output is not None,'Explicit root review and NEW output required')
        value=apply(args.plan,args.review,args.output)
    else:
        rows=validate_plan(read(args.plan));value=dict(status='valid_prepared_not_applied',rows=rows,checkpoint_payload_reads=0)
    print(json.dumps(value,indent=2))


if __name__=='__main__':main()
