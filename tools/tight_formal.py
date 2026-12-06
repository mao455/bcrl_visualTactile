"""Durable, sequential formal training and fixed complete development evaluations."""
import argparse,fcntl,json,math,os,subprocess,sys,time
from pathlib import Path
import torch
from visuotactile.dual_data import ROOT,path,atomic_json,Pool
from visuotactile.dual_training import load_config,identity


class InfrastructureFailure(RuntimeError):pass


def checkpoint(c,stage):
    file=path(c['output'])/(stage+'.pt')
    if not file.exists():return dict(epoch=0,updates=0,position=0)
    s=torch.load(file,map_location='cpu',weights_only=False)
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


class Owner:
    def __init__(self,root):
        self.root=path(root);self.root.mkdir(parents=True,exist_ok=True)
        self.lock=(self.root/'owner.lock').open('w');fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.lock.write(str(os.getpid()));self.lock.flush();self.status={};self.history=json.loads((self.root/'stages.json').read_text()) if (self.root/'stages.json').exists() else []
    def update(self,**kwargs):
        self.status.update(kwargs,owner_pid=os.getpid(),utc=time.time());atomic_json(self.root/'status.json',self.status)
    def run(self,name,args,c,stage,*,training=False):
        env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONUNBUFFERED='1',CUBLAS_WORKSPACE_CONFIG=':4096:8');log=self.root/(name+'.log')
        started=time.time();previous=None;rate=None;idle=0.;progress_file=path(c['output'])/('backend_progress.json' if stage=='backend' else 'progress.json')
        with log.open('a') as stream:
            child=subprocess.Popen([sys.executable,'-m','tools.tight_project',*args],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
            self.update(state='running',task=name,child_pid=child.pid,log=str(log.relative_to(ROOT)),started=started)
            while child.poll() is None:
                info=gpu();progress={}
                if training and progress_file.exists():
                    progress=json.loads(progress_file.read_text());speed=progress.get('step_seconds',0)
                    now=time.time()
                    if previous and progress['updates']>previous[1]:
                        measured=(now-previous[0])/(progress['updates']-previous[1]);rate=measured if rate is None else .25*measured+.75*rate
                    previous=(now,progress.get('updates',0))
                    progress['approximate_remaining_stage_seconds']=(rate or speed)*progress.get('remaining_updates',0)
                    utilization=info.get('utilization_percent',65)
                    if utilization>70:idle=min(2.,idle+.08)
                    elif utilization<60:idle=max(0.,idle-.08)
                    atomic_json(path(c['output'])/'resource_target.json',dict(idle_ratio=idle,target_utilization=[60,70],utc=now))
                self.update(gpu=info,progress=progress,elapsed_seconds=time.time()-started)
                with (self.root/'resources.jsonl').open('a') as f:f.write(json.dumps(dict(utc=time.time(),task=name,**info))+'\n')
                try:child.wait(timeout=30)
                except subprocess.TimeoutExpired:pass
        result=dict(task=name,returncode=child.returncode,seconds=time.time()-started,log=str(log.relative_to(ROOT)))
        self.history.append(result);atomic_json(self.root/'stages.json',self.history)
        if child.returncode:
            text=log.read_text()[-12000:]
            self.update(state='engineering_failure',failure=result,traceback_tail=text)
            retryable=any(x in text for x in ('CUDA out of memory','DataLoader worker','ConnectionError','Connection reset','Resource temporarily unavailable')) or child.returncode in (-9,-11)
            error=InfrastructureFailure if retryable else RuntimeError
            raise error(f'{name} exited {child.returncode}: {text[-2000:]}')
        self.update(state='stage_complete',child_pid=None)
    def evaluate(self,c,stage,epoch):
        method=c['method'];out=path(c['output'])/f'evaluations/{stage}_epoch_{epoch:04d}'
        if (out/'result.json').exists():
            result=json.loads((out/'result.json').read_text())
            if result.get('software_complete') and result.get('complete_native_episodes'):return
            raise ValueError('Existing evaluation is incomplete')
        front=path(c['output'])/(f'frontend_epoch_{epoch:04d}.pt' if stage=='frontend' else 'frontend.pt')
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
        if not result.get('software_complete') or not result.get('complete_native_episodes'):raise RuntimeError('No full-episode evaluation result')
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


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--output',default='outputs/formal_20261206');parser.add_argument('--method',choices=['all','visual_history_b','implicitrdp_fp'],default='all');a=parser.parse_args()
    owner=Owner(a.output)
    try:
        for method in ['visual_history_b','implicitrdp_fp']:
            if a.method not in ('all',method):continue
            c=load_config(f'configs/{method}.json');owner.train_stage(c,'frontend')
            if method=='visual_history_b':
                owner.run('visual_history_b_prepare_backend',['prepare','--method',method,'--stage','backend'],c,'backend')
                owner.train_stage(c,'backend')
        owner.update(state='complete',child_pid=None)
    except BaseException as e:
        owner.update(state='engineering_failure',error=repr(e));raise

if __name__=='__main__':main()
