"""Bounded tiny /tmp integration probe; no real checkpoint path is opened."""
from pathlib import Path
import fcntl
import hashlib
import importlib.util
import json
import os
import tempfile
import time

HERE=Path(__file__).resolve().parent
SOURCE=HERE/'dedup_closed_main_dp08.py'
spec=importlib.util.spec_from_file_location('closed_dp_lease_self08',SOURCE)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def pair(root,role):
    directory=root/role;directory.mkdir()
    best,last=directory/'best.pt',directory/'last.pt'
    best.write_bytes(b'tiny identical integration fixture08')
    last.write_bytes(b'tiny identical integration fixture08')
    return dict(role=role,best=str(best),last=str(last),before_best=m.checkpoint_stat(best),
        before_last=m.checkpoint_stat(last),checkpoint_sha256='tiny_fixture_only',
        potential_reclaimed_allocated_bytes=last.stat().st_blocks*512)


def states(fds):
    return [dict(fd=fd,lease=fcntl.fcntl(fd,fcntl.F_GETLEASE),
                 ino=os.fstat(fd).st_ino,nlink=os.fstat(fd).st_nlink) for fd in fds]


def checked(check):
    try:check();return dict(passed=True)
    except BaseException as error:return dict(passed=False,error=repr(error))


def original_integration():
    with tempfile.TemporaryDirectory(prefix='closed_dp_lease_self08_') as temporary:
        root=Path(temporary);rows=[pair(root,role) for role in 'AB'];completed=[]
        result=dict(kind='original_four_leases_plus_original_replace',rows=[],completed=completed)
        try:
            with m.exclusive_sources([r[k] for r in rows for k in ('best','last')]) as (fds,check):
                result['leases_before']=states(fds)
                for row in rows:
                    completed.append(m.replace_alias(row,check))
                    result['rows'].append(dict(role=row['role'],leases_after_replace=states(fds),
                        post_replace_check=checked(check)))
        except BaseException as error:result['error']=repr(error)
        result['after_closed']=[dict(role=r['role'],best=m.checkpoint_stat(r['best']),last=m.checkpoint_stat(r['last']),
            fixture_bytes_preserved=Path(r['best']).read_bytes()==Path(r['last']).read_bytes()==b'tiny identical integration fixture08',
            temporary_links=len(list(Path(r['last']).parent.glob('*.partial')))) for r in rows]
        return result


def staged_integration():
    with tempfile.TemporaryDirectory(prefix='closed_dp_lease_stage08_') as temporary:
        root=Path(temporary);row=pair(root,'A');best,last=Path(row['best']),Path(row['last'])
        temporary_link=last.with_name('last.pt.hardlink08-stage.partial')
        result=dict(kind='isolate_link_and_replace_under_two_leases',stages=[])
        with m.exclusive_sources([str(best),str(last)]) as (fds,check):
            result['stages'].append(dict(operation='acquired',leases=states(fds),check=checked(check)))
            os.link(best,temporary_link,follow_symlinks=False)
            result['stages'].append(dict(operation='os.link(best,temp)',leases=states(fds),check=checked(check)))
            os.replace(temporary_link,last);m.fsync_dir(last.parent)
            result['stages'].append(dict(operation='os.replace(temp,last)+fsync',leases=states(fds),check=checked(check)))
        result['fixture_bytes_preserved']=best.read_bytes()==last.read_bytes()==b'tiny identical integration fixture08'
        return result


if __name__=='__main__':
    result=dict(version='closed_dp_lease_self08_probe1',utc=time.time(),source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        real_checkpoint_payload_reads=0,real_alias_replacements=0,
        runs=[original_integration(),staged_integration()],
        conclusion='See actual stage checks; this is a small local integration probe, not a real dedup retry.')
    print(json.dumps(result,indent=2,allow_nan=False))
