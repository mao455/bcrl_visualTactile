"""Durable, sequential formal training and fixed complete development evaluations."""
import argparse,fcntl,json,math,os,re,shlex,signal,subprocess,sys,time
from pathlib import Path
import torch
from visuotactile.dual_data import ROOT,path,atomic_json,Pool
from visuotactile.dual_training import load_config,identity
from tools.tight_formal_report import evaluation_summary, milestone_metadata
from visuotactile.formal_runtime import PacingController


class InfrastructureFailure(RuntimeError):pass


def process_identity(pid):
    """Linux PID plus start tick; prevents confusing PID reuse with our child."""
    try:
        proc=Path('/proc')/str(pid)
        stat=(proc/'stat').read_text().rsplit(')',1)[1].split()
        if stat[0]=='Z':return None
        return dict(pid=int(pid),start_tick=int(stat[19]),command=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode(),cwd=str((proc/'cwd').resolve()))
    except (FileNotFoundError,ProcessLookupError,PermissionError):return None


def require_child_exited(status):
    pid=status.get('child_pid')
    live=process_identity(pid) if pid else None
    if live and live['cwd']==str(ROOT) and '-m tools.tight_project ' in live['command']:
        recorded=status.get('child_start_tick')
        if recorded is None or recorded==live['start_tick']:
            raise RuntimeError(f'Previous project child {pid} is still running; refusing a duplicate training/evaluation owner')


def verify_evaluation(result,front,back=None):
    summary=evaluation_summary(result)
    if not summary['complete'] or not summary['execution_verified']:return False
    metadata=milestone_metadata(front)
    if not metadata or summary['frontend_sha256']!=metadata['sha256']:return False
    if back is not None:
        metadata=milestone_metadata(back)
        if not metadata or summary['backend_sha256']!=metadata['sha256']:return False
        if metadata['identity'].get('frontend_sha256')!=summary['frontend_sha256']:return False
    return True


def verify_final_ema(c):
    latest=path(c['output'])/'frontend.pt'
    milestone=path(c['output'])/f"frontend_epoch_{c['epochs']:04d}.pt"
    recovery=torch.load(latest,map_location='cpu',weights_only=False,mmap=True)
    final=torch.load(milestone,map_location='cpu',weights_only=False,mmap=True)
    if recovery['identity']!=final['identity'] or recovery['epoch']!=final['epoch'] or recovery['updates']!=final['updates']:
        raise ValueError('Final frontend and nominal-source recovery ages differ')
    if set(recovery['ema'])!=set(final['ema']) or not all(torch.equal(recovery['ema'][k],final['ema'][k]) for k in final['ema']):
        raise ValueError('Nominal-source EMA differs from the evaluated final milestone')
    return dict(epoch=final['epoch'],updates=final['updates'],ema_tensors=len(final['ema']),maximum_difference=0,
                recovery_sha256=milestone_metadata(latest)['sha256'],milestone_sha256=milestone_metadata(milestone)['sha256'])


def checkpoint(c,stage):
    file=path(c['output'])/(stage+'.pt')
    if not file.exists():return dict(epoch=0,updates=0,position=0)
    s=torch.load(file,map_location='cpu',weights_only=False,mmap=True)
    wanted=identity(c,stage)
    if stage=='backend':
        from visuotactile.dual_data import sha256
        wanted=dict(wanted,frontend_sha256=sha256(path(c['output'])/'frontend.pt'))
    if s['identity']!=wanted:raise ValueError('Formal checkpoint identity mismatch')
    return {k:s[k] for k in ('epoch','updates','position')}


def gpu():
    try:
        output=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],text=True,timeout=5).strip().splitlines()[0]
        u,m,total=map(int,output.split(','));return dict(utilization_percent=u,memory_mib=m,total_memory_mib=total)
    except Exception as e:return dict(error=str(e))


def adoption_spec(status):
    """Adopt only the exact still-running project learner recorded by the old owner."""
    match=re.fullmatch(r'(implicitrdp_fp|visual_history_b)_(frontend|backend)_train_to_(\d+)',status.get('task',''))
    if not match:raise ValueError('Only a registered training stage can be adopted')
    live=process_identity(status.get('child_pid'))
    if not live or live['start_tick']!=status.get('child_start_tick') or live['cwd']!=str(ROOT):
        raise ValueError('Adoption child identity changed')
    args=shlex.split(live['command'])
    method,stage,epoch=match.groups()
    expected=['-m','tools.tight_project','train','--method',method,'--stage',stage]
    if args[1:8]!=expected or '--max-updates' not in args:
        raise ValueError('Adoption command differs from registered training task')
    return method,stage,int(epoch),live


def verify_adopted_completion(c,stage,epoch,steps):
    state=checkpoint(c,stage)
    required=epoch*steps
    if state['updates']<required:return False
    weight=milestone_metadata(path(c['output'])/f'{stage}_epoch_{epoch:04d}.pt')
    if not weight or weight['epoch']!=epoch or weight['updates']!=required:
        raise ValueError('Adopted child lacks the exact durable target milestone')
    if weight['identity']!=identity(c,stage) and stage!='backend':
        raise ValueError('Adopted milestone identity mismatch')
    if stage=='backend':
        from visuotactile.dual_data import sha256
        if weight['identity']!=dict(identity(c,stage),frontend_sha256=sha256(path(c['output'])/'frontend.pt')):
            raise ValueError('Adopted backend frontend binding mismatch')
    return True


class Owner:
    def __init__(self,root,adopt_running=False):
        self.root=path(root);self.root.mkdir(parents=True,exist_ok=True)
        self.lock=(self.root/'owner.lock').open('a+');fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.adoption=None
        if (self.root/'status.json').exists():
            previous_status=json.loads((self.root/'status.json').read_text())
            if adopt_running:
                adoption_spec(previous_status);self.adoption=previous_status
            else:require_child_exited(previous_status)
        elif adopt_running:raise ValueError('No recorded child to adopt')
        self.lock.seek(0);self.lock.truncate()
        self.lock.write(str(os.getpid()));self.lock.flush();self.status={};self.history=json.loads((self.root/'stages.json').read_text()) if (self.root/'stages.json').exists() else []
    def update(self,**kwargs):
        self.status.update(kwargs,owner_pid=os.getpid(),utc=time.time());atomic_json(self.root/'status.json',self.status)
    def run(self,name,args,c,stage,*,training=False):
        env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONUNBUFFERED='1',CUBLAS_WORKSPACE_CONFIG=':4096:8');log=self.root/(name+'.log')
        started=time.time();previous=None;rate=None;controller=PacingController();last_publish=0.;progress_file=path(c['output'])/('backend_progress.json' if stage=='backend' else 'progress.json')
        with log.open('a') as stream:
            child=subprocess.Popen([sys.executable,'-m','tools.tight_project',*args],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            self.child=child
            child_identity=process_identity(child.pid)
            self.update(state='running',task=name,child_pid=child.pid,child_start_tick=child_identity['start_tick'] if child_identity else None,log=str(log.relative_to(ROOT)),started=started,progress={})
            while child.poll() is None:
                info=gpu();controller.observe(info.get('utilization_percent'));progress={}
                if time.time()-last_publish<30:
                    try:child.wait(timeout=1)
                    except subprocess.TimeoutExpired:pass
                    continue
                last_publish=time.time()
                if training and progress_file.exists():
                    progress=json.loads(progress_file.read_text())
                    if progress.get('utc',0)<started:
                        progress={}
                    speed=progress.get('step_seconds',0)
                    now=time.time()
                    if previous and progress.get('updates',0)>previous[1]:
                        measured=(now-previous[0])/(progress['updates']-previous[1]);rate=measured if rate is None else .25*measured+.75*rate
                    previous=(now,progress['updates']) if progress.get('updates') else None
                    progress['approximate_remaining_stage_seconds']=(rate or speed)*progress.get('remaining_updates',0)
                    pacing=controller.update(now)
                    atomic_json(path(c['output'])/'resource_target.json',pacing)
                    info['rolling_utilization_percent']=pacing['mean_utilization']
                self.update(gpu=info,progress=progress,elapsed_seconds=time.time()-started)
                with (self.root/'resources.jsonl').open('a') as f:f.write(json.dumps(dict(utc=time.time(),task=name,**info))+'\n')
                try:child.wait(timeout=1)
                except subprocess.TimeoutExpired:pass
        result=dict(task=name,returncode=child.returncode,seconds=time.time()-started,log=str(log.relative_to(ROOT)))
        self.history.append(result);atomic_json(self.root/'stages.json',self.history)
        if child.returncode:
            text=log.read_text()[-12000:]
            self.update(state='engineering_failure',failure=result,traceback_tail=text)
            retryable=any(x in text for x in ('CUDA out of memory','DataLoader worker','ConnectionError','Connection reset','Resource temporarily unavailable')) or child.returncode in (-9,-11)
            error=InfrastructureFailure if retryable else RuntimeError
            raise error(f'{name} exited {child.returncode}: {text[-2000:]}')
        self.child=None
        self.update(state='stage_complete',child_pid=None,child_start_tick=None)
    def adopt_training(self):
        status=self.adoption
        if status is None:return
        method,stage,epoch,live=adoption_spec(status)
        c=load_config(f'configs/{method}.json');pool=Pool(c['manifest'])
        n=len(pool.ids('train')) if method=='visual_history_b' else sum(int(pool.records[i]['supervision_mask'].sum()) for i in pool.ids('train'))
        steps=n if stage=='backend' else math.ceil(n/c['effective_batch'])
        self.adopted=live;self.status=dict(status)
        self.update(state='running',adopted=True,previous_owner_pid=status.get('owner_pid'),adopted_utc=time.time())
        controller=PacingController();last_publish=0.;previous=None;rate=None
        progress_file=path(c['output'])/('backend_progress.json' if stage=='backend' else 'progress.json')
        # New pacing begins immediately without touching the learner or its RNG.
        atomic_json(path(c['output'])/'resource_target.json',controller.update(time.time()))
        while True:
            current=process_identity(live['pid'])
            if not current or current['start_tick']!=live['start_tick']:break
            if current['cwd']!=live['cwd'] or current['command']!=live['command']:
                raise ValueError('Adopted process changed command or workspace')
            info=gpu();controller.observe(info.get('utilization_percent'));now=time.time()
            if now-last_publish>=30:
                progress=json.loads(progress_file.read_text()) if progress_file.exists() else {}
                if previous and progress.get('updates',0)>previous[1]:
                    measured=(now-previous[0])/(progress['updates']-previous[1]);rate=measured if rate is None else .25*measured+.75*rate
                previous=(now,progress['updates']) if progress.get('updates') else None
                if rate is not None:progress['approximate_remaining_stage_seconds']=rate*progress.get('remaining_updates',0)
                pacing=controller.update(now);atomic_json(path(c['output'])/'resource_target.json',pacing)
                info['rolling_utilization_percent']=pacing['mean_utilization']
                self.update(gpu=info,progress=progress,elapsed_seconds=now-status['started'])
                with (self.root/'resources.jsonl').open('a') as f:f.write(json.dumps(dict(utc=now,task=status['task'],**info))+'\n')
                last_publish=now
            time.sleep(1)
        verified=verify_adopted_completion(c,stage,epoch,steps)
        result=dict(task=status['task'],returncode=None,adopted=True,durable_completion_verified=verified,
                    seconds=time.time()-status['started'],log=status.get('log'))
        self.history.append(result);atomic_json(self.root/'stages.json',self.history)
        self.adopted=None;self.adoption=None
        self.update(state='stage_complete' if verified else 'interrupted_resume_required',child_pid=None,child_start_tick=None)
        # An unknown process exit is never labelled exit-code 0. If it stopped
        # early, the ordinary strict checkpoint resume below completes the stage.

    def evaluate(self,c,stage,epoch):
        method=c['method'];out=path(c['output'])/f'evaluations/{stage}_epoch_{epoch:04d}'
        front=path(c['output'])/(f'frontend_epoch_{epoch:04d}.pt' if stage=='frontend' else 'frontend.pt')
        back=path(c['output'])/f'backend_epoch_{epoch:04d}.pt' if stage=='backend' else None
        if (out/'result.json').exists():
            result=json.loads((out/'result.json').read_text())
            if verify_evaluation(result,front,back):return
            raise ValueError('Existing evaluation is incomplete, lacks execution verification, or has a different checkpoint identity')
        args=['evaluate','--method',method,'--checkpoint',str(front),'--full-episode','--num-envs','2','--evaluation-output',str(out)]
        if method=='visual_history_b':
            if stage=='frontend':args+=['--frontend-only']
            else:args+=['--backend-checkpoint',str(path(c['output'])/f'backend_epoch_{epoch:04d}.pt')]
        for attempt in range(3):
            try:
                self.run(f'{method}_{stage}_eval_{epoch:04d}',args,c,stage);break
            except InfrastructureFailure:
                if attempt==2:raise
                time.sleep(30)
        result=json.loads((out/'result.json').read_text())
        if not verify_evaluation(result,front,back):raise RuntimeError('Full evaluation/registration/checkpoint/execution verification failed')
    def offline_evaluate(self,c,stage,epoch):
        file=path(c['output'])/f'validation/{stage}_epoch_{epoch:04d}.json'
        weight=path(c['output'])/f'{stage}_epoch_{epoch:04d}.pt'
        metadata=milestone_metadata(weight)
        if not file.exists():
            args=['evaluate','--method',c['method'],'--stage',stage,'--checkpoint',str(weight),'--metrics-output',str(file)]
            for attempt in range(3):
                try:
                    self.run(f"{c['method']}_{stage}_validation_{epoch:04d}",args,c,stage);break
                except InfrastructureFailure:
                    if attempt==2:raise
                    time.sleep(30)
        value=json.loads(file.read_text());metrics=value['metrics']
        pool=Pool(c['manifest']);expected=sum(int(pool.records[i]['supervision_mask'].sum()) for i in pool.ids('validation'))
        actual=metrics['valid_ticks'] if stage=='backend' else metrics['execution_channels']//29
        if value['checkpoint_sha256']!=metadata['sha256'] or value['identity']!=identity(c,stage) or actual!=expected:
            raise ValueError('Offline validation checkpoint/data identity or valid-action coverage mismatch')
        if stage=='backend' and value.get('frontend_sha256')!=metadata['identity'].get('frontend_sha256'):
            raise ValueError('Offline feedback validation used a different nominal frontend')
        if not all(math.isfinite(v) for v in metrics.values() if isinstance(v,(float,int))):
            raise ValueError('Nonfinite offline validation result')

    def train_stage(self,c,stage):
        method=c['method'];p=Pool(c['manifest']);n=len(p.ids('train')) if method=='visual_history_b' else sum(int(p.records[i]['supervision_mask'].sum()) for i in p.ids('train'))
        steps=n if stage=='backend' else math.ceil(n/c['effective_batch'])
        milestones=c['backend_milestones'] if stage=='backend' else c['milestones']
        for epoch in milestones:
            state=checkpoint(c,stage);remaining=epoch*steps-state['updates']
            for attempt in range(3):
                state=checkpoint(c,stage);remaining=epoch*steps-state['updates']
                if remaining<=0:break
                args=['train','--method',method,'--stage',stage,'--max-updates',str(remaining)]
                file=path(c['output'])/(stage+'.pt')
                if file.exists():args+=['--resume',str(file)]
                try:
                    self.run(f'{method}_{stage}_train_to_{epoch:04d}',args,c,stage,training=True);break
                except InfrastructureFailure:
                    if attempt==2:raise
                    time.sleep(30)
            state=checkpoint(c,stage)
            if state['updates']<epoch*steps:raise RuntimeError('Training returned before required milestone')
            self.evaluate(c,stage,epoch)
            self.offline_evaluate(c,stage,epoch)
            if stage=='frontend':
                from tools.tight_weight_audit import actual_checkpoint
                atomic_json(path(c['output'])/'source_weights.json',actual_checkpoint(path(c['output'])/'frontend.pt'))


def main():
    if (ROOT/"configs/research_cancellation.json").exists():
        raise SystemExit("Retired formal owner: FP cancelled; use matched A/B owner")
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--output',default='outputs/formal_20261206');parser.add_argument('--method',choices=['all','visual_history_b','implicitrdp_fp'],default='all');parser.add_argument('--adopt-running',action='store_true');a=parser.parse_args()
    owner=Owner(a.output,adopt_running=a.adopt_running)
    failures={}
    def interrupted(signum,frame):
        raise InterruptedError(f'Owner received signal {signum}')
    signal.signal(signal.SIGTERM,interrupted)
    try:
        owner.adopt_training()
        for method in ['visual_history_b','implicitrdp_fp']:
            if a.method not in ('all',method):continue
            try:
                c=load_config(f'configs/{method}.json');owner.train_stage(c,'frontend')
                if method=='visual_history_b':
                    atomic_json(path(c['output'])/'nominal_frontend_identity.json',verify_final_ema(c))
                    owner.run('visual_history_b_prepare_backend',['prepare','--method',method,'--stage','backend'],c,'backend')
                    owner.train_stage(c,'backend')
            except (InterruptedError,KeyboardInterrupt):raise
            except Exception as e:
                failures[method]=repr(e)
                owner.update(state='method_failed',method_failures=failures,error=repr(e))
                # Independent method can proceed; invalid experiments are never
                # silently declared complete or reinitialized with new parameters.
        owner.update(state='engineering_failure' if failures else 'complete',child_pid=None,method_failures=failures)
        if failures:raise RuntimeError(str(failures))
    except BaseException as e:
        child=getattr(owner,'child',None)
        if child is not None and child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try:child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGKILL);child.wait()
        adopted=getattr(owner,'adopted',None)
        owner.update(state='engineering_failure',child_pid=adopted['pid'] if adopted else None,error=repr(e));raise

if __name__=='__main__':main()
