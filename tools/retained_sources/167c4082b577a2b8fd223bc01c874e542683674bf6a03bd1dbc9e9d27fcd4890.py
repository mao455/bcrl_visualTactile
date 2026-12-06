"""Continue only never-started main after user resource amendment; no retry."""
import os
import signal
import sys
import time
import traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import wait_then_main_recovery05 as base
OUT=HERE/'wait_main_shared06'


class Waiter(base.Waiter):
    def main(self):
        self.finite()
        base.require(not OUT.exists(),'Preserve any prior amended waiter')
        base.require(not (HERE/'driver_main_recovery05').exists(),'Main has already started')
        base.require(base.read(HERE/'wait_main_recovery05/status.json')['stage']=='stopped_with_evidence',
            'Prior idle waiter must be explicitly superseded')
        frozen=base.frozen_identity()
        amendment=base.read(HERE/'SHARED_CAPACITY06_REGISTRATION.json')
        for path,sha in amendment['source_sha256'].items():base.require(base.digest(path)==sha,'Capacity amendment source differs')
        OUT.mkdir(exist_ok=False)
        self.write(OUT/'registration.json',dict(utc=time.time(),deadline=self.deadline,frozen=frozen,
            amendment_sha256=base.digest(HERE/'SHARED_CAPACITY06_REGISTRATION.json'),
            scope='User-authorized concurrent capacity; identical 15+81 collection and one never-started scientific main; no physical retries'))
        while True:
            self.finite();closed=base.closure()
            if closed is not None:break
            self.note('waiting_exact_collection_suffix_closure');time.sleep(10)
        base.verify_identity(frozen)
        self.write(OUT/'observed_collection_closure.json',closed)
        if base.index_state()=='absent':self.run('aggregate_and_publish_once',base.aggregate_command())
        summary=base.validate_index();base.verify_identity(frozen)
        self.write(OUT/'validated_aggregate.json',dict(utc=time.time(),summary=summary,overwrite_attempts=0))
        self.run('reviewed_main',[sys.executable,str(HERE/'run_main_shared06.py')])
        self.note('reviewed_main_closed',report_required=True,collection_retries=0)


def main():
    os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
    def interrupted(signum,frame):raise KeyboardInterrupt(signum)
    for sig in (signal.SIGTERM,signal.SIGHUP):signal.signal(sig,interrupted)
    base.OUT=OUT
    waiter=Waiter()
    try:waiter.main()
    except BaseException as exc:
        if OUT.exists():
            waiter.write(OUT/'failure.json',dict(utc=time.time(),error=repr(exc),traceback=traceback.format_exc()))
            waiter.note('stopped_with_evidence',error=repr(exc))
        raise


if __name__=='__main__':main()
