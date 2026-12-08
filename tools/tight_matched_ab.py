"""Singleton matched A/B experiment through exactly one shared DAgger round."""
import argparse,fcntl,json,math,os,signal,subprocess,sys,time
from pathlib import Path
import torch
from visuotactile.dual_data import ROOT,path,sha256,atomic_json,Pool
from visuotactile.dual_training import load_config,identity
from tools.tight_formal import process_identity,require_child_exited,checkpoint,verify_final_ema,gpu as gpu_snapshot
from tools.tight_ab_selection import verified_result,rank,paired
from visuotactile.dual_runtime import CONTROLLER_RUNTIME,EVALUATION_DIRECTORY

OUT=ROOT/'outputs/matched_ab_20261207'
METHODS=('visual_history_a','visual_history_b')

def is_cross_hand_command(argv,cwd):
    """Match the executed script, never a shell command or an output argument."""
    if not argv:return False
    script=argv[0]
    if Path(script).name.startswith('python'):
        index=1
        while index<len(argv) and argv[index].startswith('-'):
            option=argv[index]
            if option in ('-c','-m','-'):return False
            index+=2 if option in ('-W','-X') else 1
        if index>=len(argv):return False
        script=argv[index]
    candidate=Path(script)
    if not candidate.is_absolute():candidate=Path(cwd)/candidate
    candidate=candidate.resolve()
    roots=(ROOT.parent/'fingereye_transfer_fix_20261205',ROOT.parent/'grasp_small_obj/FingerEyeLab')
    return candidate.name in {'priority_queue.py','run_grasp.py','sim_backend.py'} and any(
        candidate.is_relative_to(root) for root in roots)


def external_work():
    active=[]
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():continue
        live=process_identity(int(proc.name))
        if not live:continue
        try:args=[os.fsdecode(v) for v in (proc/'cmdline').read_bytes().split(b'\0') if v]
        except (FileNotFoundError,ProcessLookupError,PermissionError):continue
        if is_cross_hand_command(args,live['cwd']):active.append(live)
    return active

class Owner:
    def __init__(self):
        OUT.mkdir(parents=True,exist_ok=True);self.lock=(OUT/'owner.lock').open('a+')
        fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'status.json').exists():
            previous=json.loads((OUT/'status.json').read_text());live=process_identity(previous.get('child_pid')) if previous.get('child_pid') else None
            if live and live['start_tick']==previous.get('child_start_tick'):raise RuntimeError('Previous matched worker still alive; no duplicate owner')
        self.child=None;self.state={};self.plan=json.loads(path('configs/matched_ab_research.json').read_text())
        self.history=json.loads((OUT/'stages.json').read_text()) if (OUT/'stages.json').exists() else []
    def update(self,**values):
        self.state.update(values,owner_pid=os.getpid(),utc=time.time());atomic_json(OUT/'status.json',self.state)
    def wait_resource(self):
        policy=self.plan.get('external_gpu_policy','wait')
        if policy not in ('wait','concurrent'):raise ValueError('Unknown external_gpu_policy')
        if policy=='concurrent':
            self.update(external=external_work(),resource_policy=policy)
            return
        while True:
            active=external_work()
            if not active:break
            self.update(state='waiting_external_cross_hand',external=active,child_pid=None)
            time.sleep(30)
        self.update(external=[])
    def run(self,name,module,args,*,gpu=True,progress=None):
        if gpu:self.wait_resource()
        target_updates=None
        if module=='tools.tight_project' and args[0]=='train':
            c=load_config(args[args.index('--config')+1]);stage=args[args.index('--stage')+1]
            target_updates=checkpoint(c,stage)['updates']+int(args[args.index('--max-updates')+1])
        for attempt in range(3):
            if attempt and target_updates is not None:
                remaining=target_updates-checkpoint(c,stage)['updates']
                if remaining<=0:return
                args=list(args);args[args.index('--max-updates')+1]=str(remaining)
                weight=str(path(c['output'])/(stage+'.pt'))
                if '--resume' in args:args[args.index('--resume')+1]=weight
                else:args+=['--resume',weight]
            env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',PYTHONUNBUFFERED='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
            log=OUT/(name+'.log');started=time.time()
            with log.open('a') as stream:
                child=subprocess.Popen([sys.executable,'-m',module,*args],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                self.child=child;live=process_identity(child.pid)
                self.update(state='running',task=name,child_pid=child.pid,child_start_tick=live['start_tick'] if live else None,started=started,log=str(log.relative_to(ROOT)),attempt=attempt,error=None,progress={})
                while True:
                    try:child.wait(timeout=30)
                    except subprocess.TimeoutExpired:pass
                    value={}
                    if progress and path(progress).exists():
                        value=json.loads(path(progress).read_text())
                        value['estimated_remaining_seconds']=value.get('step_seconds',0)*value.get('remaining_updates',0)
                    self.update(elapsed_seconds=time.time()-started,progress=value,gpu=gpu_snapshot())
                    if child.poll() is not None:break
            self.child=None;self.update(state='stage_complete' if child.returncode==0 else 'engineering_failure',child_pid=None,child_start_tick=None,returncode=child.returncode)
            self.history.append(dict(task=name,started=started,ended=time.time(),seconds=time.time()-started,
                returncode=child.returncode,log=str(log.relative_to(ROOT)),module=module,args=list(map(str,args))))
            atomic_json(OUT/'stages.json',self.history)
            if child.returncode==0:return
            tail=log.read_text()[-10000:]
            self.update(state='engineering_failure',error=tail[-3000:])
            if attempt==2 or not any(t in tail for t in ('CUDA out of memory','Connection reset','Resource temporarily unavailable','DataLoader worker')):
                raise RuntimeError(f'{name} failed: {tail[-3000:]}')
            self.wait_resource()
    def command(self,cfile,operation,stage,extra=(),name=None):
        c=load_config(cfile)
        self.run(name or f"{Path(c['output']).name}_{stage}_{operation}",'tools.tight_project',
            [operation,'--method',c['method'],'--config',str(cfile),'--stage',stage,*map(str,extra)],
            gpu=operation!='prepare' or stage=='backend',progress=path(c['output'])/('backend_progress.json' if stage=='backend' else 'progress.json'))
    def train_to(self,cfile,stage,epoch):
        c=load_config(cfile);pool=Pool(c['manifest']);n=len(pool.ids('train'));steps=n if stage=='backend' else math.ceil(n/c['effective_batch'])
        state=checkpoint(c,stage);remaining=epoch*steps-state['updates']
        if remaining>0:
            extra=['--max-updates',remaining]
            weight=path(c['output'])/(stage+'.pt')
            if weight.exists():extra+=['--resume',weight]
            self.command(cfile,'train',stage,extra,name=f"{Path(c['output']).name}_{stage}_to_{epoch:04d}")
        state=checkpoint(c,stage)
        if state['updates']<epoch*steps:raise ValueError('Incomplete durable training stage')
        weight=path(c['output'])/f'{stage}_epoch_{epoch:04d}.pt'
        if not weight.exists():raise ValueError('Missing fixed milestone')
    def evaluate(self,cfile,stage,epoch,*,evaluation_root='expanded'):
        c=load_config(cfile);out=path(c['output'])/f'{evaluation_root}/{stage}_epoch_{epoch:04d}'
        front=path(c['output'])/('frontend.pt' if stage=='backend' else f'frontend_epoch_{epoch:04d}.pt')
        back=path(c['output'])/f'backend_epoch_{epoch:04d}.pt' if stage=='backend' else None
        if not (out/'result.json').exists():
            args=['--full-episode','--evaluation-cohort','expanded','--num-envs',self.plan['evaluation_lanes'],'--evaluation-output',out,'--checkpoint',front]
            args+=['--backend-checkpoint',back] if back else ['--frontend-only']
            self.command(cfile,'evaluate',stage,args,name=f"{Path(c['output']).name}_{stage}_{evaluation_root}_{epoch:04d}")
        if back:verified_result(out/'result.json',c['method'],front,back)
        metrics=out/'offline.json'
        if not metrics.exists():self.command(cfile,'evaluate',stage,['--checkpoint',back or front,'--metrics-output',metrics],name=f"{Path(c['output']).name}_{stage}_offline_{epoch:04d}")
        return str((out/'result.json').relative_to(ROOT))
    def select(self,cfile,*,evaluation_root='expanded'):
        c=load_config(cfile);front=path(c['output'])/'frontend.pt';candidates=[]
        for epoch in self.plan['selection_epochs']:
            file=path(c['output'])/f'{evaluation_root}/backend_epoch_{epoch:04d}/result.json';back=path(c['output'])/f'backend_epoch_{epoch:04d}.pt'
            result=verified_result(file,c['method'],front,back);candidates.append((rank(result,epoch),epoch,file,back))
        _,epoch,file,back=max(candidates)
        return dict(config=str(cfile),frontend=str(front.relative_to(ROOT)),frontend_sha256=sha256(front),backend=str(back.relative_to(ROOT)),backend_sha256=sha256(back),evaluation=str(file.relative_to(ROOT)),evaluation_sha256=sha256(file),selected_backend_epoch=epoch,selection_rule=self.plan['selection_rule'])
    def execute(self):
        from visuotactile.research_control import require_method_enabled
        require_method_enabled("visual_history_a")
        if (OUT/'issued_history_repair_hold.json').exists():
            from tools.tight_issued_history_repair import execute_repair
            return execute_repair(self)
        a='configs/visual_history_a.json';b='configs/visual_history_b.json'
        # CPU audit and actual one-update/reload gate precede any scientific run.
        if not (OUT/'audit.json').exists():
            from tools.tight_ab_audit import audit
            atomic_json(OUT/'audit.json',audit())
        if not (OUT/'smoke_passed.json').exists():
            self.run('a_real_cuda_gate','tools.tight_ab_smoke',['--device','cuda'])
            line=(OUT/'a_real_cuda_gate.log').read_text().splitlines()[-1];value=json.loads(line)
            if not value.get('strict_reload') or len(value.get('updates',[]))!=2:raise ValueError('A optimization gate failed')
            atomic_json(OUT/'smoke_passed.json',value)
        self.train_to(a,'frontend',1)
        self.evaluate(b,'backend',30)
        for epoch in (1,10,30,60):
            self.train_to(a,'frontend',epoch);self.evaluate(a,'frontend',epoch)
            if epoch==10:self.evaluate(b,'backend',60)
        c=load_config(a);atomic_json(path(c['output'])/'nominal_frontend_identity.json',verify_final_ema(c))
        self.command(a,'prepare','backend')
        for epoch in self.plan['milestones']:
            self.train_to(a,'backend',epoch);self.evaluate(a,'backend',epoch)
            if epoch==10:self.evaluate(b,'backend',10)
        from visuotactile.dual_dagger_collection import prepare,build_completion_gate,aggregate_shared
        stage_inputs={}
        for method in METHODS:
            config=f'configs/{method}.json';c=load_config(config);directory=path(c['output'])
            stage_inputs[method]={epoch:dict(config=config,frontend=str(directory/'frontend.pt'),
                backend=str(directory/f'backend_epoch_{epoch:04d}.pt'),evaluation=str(directory/f'expanded/backend_epoch_{epoch:04d}/result.json')) for epoch in self.plan['selection_epochs']}
        gate=build_completion_gate(OUT/'selection.json',stage_inputs)
        selected=gate['methods']
        capture=OUT/'dagger01';raw='data/dagger_shared01'
        if not (capture/'plan.json').exists():prepare(OUT/'selection.json',capture,raw,self.plan['dagger_training_families'])
        for method in METHODS:
            if not (capture/method/'result.json').exists():self.run(method+'_dagger_collect','tools.tight_dual_dagger_collect',['collect','--output',str(capture),'--method',method])
        from visuotactile.shared_dagger import supplement_config
        manifest='data/dagger_shared01/shared/manifest.json'
        aggregate_shared(capture,manifest);merged=Pool(manifest).manifest
        original_count=len(Pool().ids('train'))
        added_histories=len(merged['splits']['train'])-original_count
        if not added_histories:
            atomic_json(OUT/'empty_shared_round.json',dict(admitted_new_histories=0,
                action='same predeclared matched continuation budget on original pool; no invented labels or second round',
                limitation='No DAgger data benefit can be claimed without admitted corrective data'))
        supplements={m:supplement_config(m,selected[m],manifest,epochs=self.plan['supplement_frontend_epochs'],backend_epochs=self.plan['supplement_backend_epochs']) for m in METHODS}
        for method,file in supplements.items():
            self.train_to(file,'frontend',8);self.command(file,'prepare','backend')
            for epoch in (10,30,60):self.train_to(file,'backend',epoch);self.evaluate(file,'backend',epoch)
        comparisons={};values={}
        for method in METHODS:
            values[method+'_base']=json.loads(path(selected[method]['evaluation']).read_text())
            final=path(load_config(supplements[method])['output'])/'expanded/backend_epoch_0060/result.json'
            values[method+'_dagger']=json.loads(final.read_text())
            comparisons[method+'_dagger_effect']=paired(values[method+'_base'],values[method+'_dagger'])
        comparisons['base_A_vs_B']=paired(values[METHODS[0]+'_base'],values[METHODS[1]+'_base'])
        comparisons['dagger_A_vs_B']=paired(values[METHODS[0]+'_dagger'],values[METHODS[1]+'_dagger'])
        result=dict(comparisons=comparisons,selected=selected,summaries={k:v['summary'] for k,v in values.items()},shared_pool_histories=len(merged['splits']['train']),admitted_new_histories=added_histories,sealed_test_opened=False)
        atomic_json(OUT/'final_result.json',result)
        from tools.tight_matched_finalize import finalize
        self.update(state='finalizing',task='verify_cleanup_commit',child_pid=None)
        finalize(supplements,self.history)
        self.update(state='complete',task=None,child_pid=None,all_own_workers_exited=True)
        from tools.tight_matched_report import write_report
        write_report()

def main():
    owner=Owner()
    def stop(signum,frame):raise InterruptedError('Matched owner stopped')
    signal.signal(signal.SIGTERM,stop)
    try:owner.execute()
    except BaseException as error:
        if owner.child and owner.child.poll() is None:
            os.killpg(owner.child.pid,signal.SIGTERM)
            try:owner.child.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(owner.child.pid,signal.SIGKILL);owner.child.wait()
        owner.update(state='engineering_failure',error=repr(error),child_pid=None);raise
if __name__=='__main__':main()
