"""Immutable resource-only amendment to the reviewed main05 scientific stages."""
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback
import psutil

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import run_main_recovery05 as base
import shared_capacity06 as capacity


def resident_budget(name):
    # Historical single DP peak14,018MiB, cache746MiB, collection/evaluation
    # context~10GiB. These include conservative additional headroom; fixed
    # 4GiB VRAM/10GiB RAM reserve is added separately. No util-as-VRAM proxy.
    if name=='train_four_components_parallel_rears':return 14848,22*2**30
    if name=='cache_own_observations':return 2048,6*2**30
    if name.startswith('evaluate_'):return 11264,16*2**30
    if name in base.STANDALONE_CUDA_STAGES:return 1024,2*2**30
    raise ValueError('Unknown GPU admission stage '+name)


class Driver(base.Driver):
    def run(self,name,args,gpu):
        amendment=base.read(HERE/'SHARED_CAPACITY06_REGISTRATION.json')
        for path,sha in amendment['source_sha256'].items():
            base.require(base.digest(path)==sha,'Registered shared capacity source changed: '+path)
        if not (base.OUT/'shared_capacity06_binding.json').exists():
            self.write(base.OUT/'shared_capacity06_binding.json',dict(utc=time.time(),
                amendment_sha256=base.digest(HERE/'SHARED_CAPACITY06_REGISTRATION.json'),amendment=amendment))
        return super().run(name,args,gpu)

    def gpu_gate(self,name):
        gpu,ram=resident_budget(name)
        while True:
            self.finite()
            try:
                row=base.read(capacity.AUDIT/'resource_watch_v4_status.json')
                decision=capacity.startup_row(row,psutil.Process(row['pid']),time.time(),allow_gap=True)
                real=capacity.capacity_decision(capacity.live_capacity(),gpu_resident_mib=gpu,ram_resident_bytes=ram)
                base.require(real['ready'],'Remaining capacity below stage peak plus reserve')
                fresh=base.read(capacity.AUDIT/'resource_watch_v4_status.json')
                capacity.startup_row(fresh,psutil.Process(fresh['pid']),time.time(),allow_gap=True)
                self.write(base.OUT/(name+'_shared_capacity06_admission.json'),dict(utc=time.time(),watcher=decision,
                    watcher_status=fresh,capacity=real,context='Actual remaining free capacity; external GPU/Python presence allowed'))
                return
            except (OSError,KeyError,TypeError,ValueError,psutil.Error,base.subprocess.SubprocessError) as exc:
                self.note('waiting_actual_shared_capacity_before_'+name,reason=repr(exc))
                time.sleep(5)

    def main(self):
        base.require(not (HERE/'driver_main_recovery05').exists(),'Preserve existing main attempt')
        base.require((HERE/'SHARED_CAPACITY06_REGISTRATION.json').is_file(),'Resource amendment must be frozen before main')
        registration=base.read(HERE/'SHARED_CAPACITY06_REGISTRATION.json')
        for path,sha in registration['source_sha256'].items():
            base.require(base.digest(path)==sha,'Capacity06 immutable source differs: '+path)
        # Preserve original scientific job, pool, training, tests, epochs and
        # failure policy. Only the rear resource wrapper command is amended.
        base.stages=shared_stages
        super().main()


ORIGINAL_STAGES=base.stages
def shared_stages(*args,**kwargs):
    for name,command,gpu in ORIGINAL_STAGES(*args,**kwargs):
        if name=='train_four_components_parallel_rears':
            command=['-m',base.MODULE+'parallel_rear_shared06','project','train','--job',str(HERE/'proposed_main_train_shared06.json')]
        yield name,command,gpu


def main():
    os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
    def interrupted(signum,frame):raise KeyboardInterrupt(signum)
    for sig in (signal.SIGTERM,signal.SIGHUP):signal.signal(sig,interrupted)
    driver=Driver()
    try:driver.main()
    except BaseException as exc:
        if base.OUT.exists():
            driver.write(base.OUT/'failure.json',dict(utc=time.time(),error=repr(exc),traceback=traceback.format_exc()))
            driver.note('stopped_with_evidence',error=repr(exc))
        raise


if __name__=='__main__':main()
