"""Advance each closed learning owner to its registered eight autonomous development cases."""
import json,os,subprocess,sys,time
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.training_resources import atomic_json
stage=ROOT/'staging';tracking=ROOT/'r02_learning_to_eval.json'
assert not tracking.exists(),'Transition identity already attempted'
record=dict(pid=os.getpid(),started_utc=time.time(),roles={},max_gpu_owners=2,auto_retry=False)
atomic_json(tracking,record)
workers={};guards={};logs={};last=0
while len([v for v in record['roles'].values() if 'evaluation_exit' in v])<2:
    if time.time()>read(ROOT/'session.json')['deadline']-1800:raise RuntimeError('Insufficient finite-window reserve')
    for role in 'AB':
        if role not in record['roles']:
            learning=ROOT/f'correction_r02_{role}_e60_attempt01'
            if not (learning/'project_exit.json').exists():continue
            assert read(learning/'project_exit.json')['children_reaped']
            assert read(learning/'project_complete.json')['stages']==6
            subprocess.run([sys.executable,str(stage/'audit_r02_rear.py'),role,'--final'],check=True)
            subprocess.run([sys.executable,str(stage/'prepare_r02_eval.py'),role],check=True)
            out=ROOT/f'r02_eval_{role}_e60_attempt01'
            job=PROJECT/'configs/experiments/ab_next_stage_20261203'/f'{out.name}.json'
            log=(stage/f'{out.name}.owner.log').open('x');logs[role]=log
            command=[sys.executable,'-m','tools.tight_project','evaluate','--job',str(job)]
            workers[role]=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            record['roles'][role]=dict(learning_complete_utc=time.time(),evaluation_owner_pid=workers[role].pid,
                evaluation_root=str(out),command=command)
            atomic_json(tracking,record);print(json.dumps(dict(event='evaluation_started',role=role,pid=workers[role].pid)),flush=True)
        elif 'evaluation_exit' not in record['roles'][role]:
            out=Path(record['roles'][role]['evaluation_root']);worker=workers[role]
            if role not in guards and (out/'project_job_started.json').exists():
                guards[role]=subprocess.Popen([sys.executable,str(stage/'startup_guard_attempt.py'),str(out)],stdout=logs[role],stderr=subprocess.STDOUT)
            if worker.poll() is not None:
                code=worker.wait();logs[role].flush()
                if role in guards:guards[role].wait(timeout=10)
                logs[role].close();record['roles'][role].update(evaluation_exit=code,evaluation_exit_utc=time.time())
                atomic_json(tracking,record);print(json.dumps(dict(event='evaluation_exited',role=role,code=code)),flush=True)
    if time.time()-last>30:
        snapshot={}
        for role in 'AB':
            p=ROOT/f'correction_r02_{role}_e60_attempt01'/role/'backend'/role/'training/progress.json'
            snapshot[role]=dict(state=record['roles'].get(role),training={k:read(p).get(k) for k in ['epoch','updates','utc']} if p.exists() else None)
        print(json.dumps(dict(utc=time.time(),progress=snapshot)),flush=True);last=time.time()
    time.sleep(1)
record['finished_utc']=time.time();atomic_json(tracking,record)
subprocess.run([sys.executable,str(stage/'audit_r02_front_exposure.py')],check=True)
subprocess.run([sys.executable,str(stage/'audit_r02_training.py')],check=True)
if all(v['evaluation_exit']==0 for v in record['roles'].values()):
    subprocess.run([sys.executable,str(stage/'audit_r02_eval.py'),'r02'],check=True)
    subprocess.run([sys.executable,str(stage/'audit_r02_online_geometry.py'),'r02'],check=True)
