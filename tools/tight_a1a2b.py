"""Exclusive, resumable A1/A2/B owner. No new collection or sealed evaluation."""
import argparse,copy,fcntl,json,math,os,signal,subprocess,sys,time
from pathlib import Path
import torch
from visuotactile.dual_data import ROOT,path,sha256,atomic_json,Pool
from visuotactile.dual_training import load_config,identity,frontend_path
from tools.tight_formal import process_identity,gpu
from tools.tight_ab_selection import verified_result,rank,paired
from visuotactile.dual_runtime import CONTROLLER_RUNTIME,EVALUATION_DIRECTORY

OUT=path('outputs/matched_a1a2b_20261208')
METHODS=('visual_history_a1','visual_history_a2','visual_history_b')
ENV=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',PYTHONUNBUFFERED='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')

def source_identity():
    files=list((ROOT/'visuotactile').rglob('*.py'))+[ROOT/'tools/tight_dual.py',ROOT/'tools/tight_dual_acceptance.py']
    return {str(f.relative_to(ROOT)):sha256(f) for f in files}

def state(c,stage):
    f=frontend_path(c) if stage=='frontend' else path(c['output'])/'backend.pt'
    if not f.exists():return dict(updates=0,epoch=0)
    saved=torch.load(f,map_location='cpu',weights_only=False)
    expected=identity(c,stage)
    if stage=='backend':expected['frontend_sha256']=sha256(frontend_path(c))
    if c.get('frontend_reuse') and stage=='frontend':
        from visuotactile.dual_training import validate_frontend_reuse
        expected=identity(validate_frontend_reuse(c),'frontend')
    if saved['identity']!=expected:raise ValueError('Durable state identity differs: '+str(f))
    return {k:saved[k] for k in ('updates','epoch')}

class Owner:
    def __init__(self):
        OUT.mkdir(exist_ok=True);self.locks=[]
        for f in (OUT/'owner.lock',path('outputs/matched_ab_20261207/owner.lock')):
            lock=f.open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);self.locks.append(lock)
        old=json.loads((OUT/'status.json').read_text()) if (OUT/'status.json').exists() else {}
        live=process_identity(old.get('child_pid',0)) if old.get('child_pid') else None
        if live and live['start_tick']==old.get('child_start_tick'):raise RuntimeError('Owned child is still active')
        self.child=None;self.status={};self.history=json.loads((OUT/'stages.json').read_text()) if (OUT/'stages.json').exists() else []
        self.plan=json.loads(path('configs/matched_a1a2b_research.json').read_text())
    def update(self,**kw):
        self.status.update(kw,owner_pid=os.getpid(),utc=time.time());atomic_json(OUT/'status.json',self.status)
        text=['# A1 / A2 / B 实时进度','',f"状态：{self.status.get('state')}；阶段：{self.status.get('task','')}。",'',
            'B基础60/60保留；A1复用严格核验的A0几何前端，完整后端从头；A2联合58维前后端从头。',
            '原125/6；修复历史与逐lane顺序编码；封存终测关闭；无新采集、无推送。','',
            '| 方法 | 前端实际更新 | 后端实际更新 |','|---|---:|---:|']
        for method in METHODS:
            c=load_config('configs/'+method+'.json');counts=[]
            for stage in ('frontend','backend'):
                progress=path(c['output'])/('progress.json' if stage=='frontend' else 'backend_progress.json')
                if stage=='frontend' and c.get('frontend_reuse'):counts.append('3780（原SHA复用）')
                elif progress.exists():
                    p=json.loads(progress.read_text());counts.append(f"{p['updates']}/{p['total_updates']}")
                else:counts.append('尚未启动')
            text.append('| '+method+' | '+' | '.join(counts)+' |')
        p=self.status.get('progress',{})
        if p.get('remaining_updates') is not None:text.extend(['',f"当前阶段剩余更新 {p['remaining_updates']}；最近更新 {p.get('step_seconds',0):.3f} 秒。ETA仅当前阶段：{p.get('remaining_updates',0)*p.get('step_seconds',0)/3600:.2f}小时，不含后续缓存、评估与补训。"])
        text.extend(['','已完成阶段与实际命令：stages.json；现场权重核验：onsite_verified.json；验收：acceptance_matrix.json；数据：historical_pool_audit.json。','',f"最近错误：{self.status.get('error') or '无'}"])
        tmp=OUT/'report.md.tmp';tmp.write_text('\n'.join(text)+'\n');tmp.replace(OUT/'report.md')
    def run(self,name,module,args,progress=None):
        code=source_identity();launch=dict(module=module,args=list(map(str,args)),source=code,head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),utc=time.time())
        receipt=OUT/'launches'/f'{name}_{time.time_ns()}.json';atomic_json(receipt,launch)
        log=OUT/(name+'.log');started=time.time()
        with log.open('a') as stream:
            child=subprocess.Popen([sys.executable,'-m',module,*map(str,args)],cwd=ROOT,env=ENV,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True);self.child=child
            live=process_identity(child.pid)
            self.update(state='running',task=name,child_pid=child.pid,child_start_tick=live['start_tick'] if live else None,command=launch['args'],started=started,log=str(log.relative_to(ROOT)),error=None,progress={})
            while child.poll() is None:
                try:child.wait(timeout=30)
                except subprocess.TimeoutExpired:pass
                value=json.loads(path(progress).read_text()) if progress and path(progress).exists() else {}
                self.update(progress=value,gpu=gpu(),elapsed_seconds=time.time()-started)
        self.child=None
        record=dict(task=name,started=started,ended=time.time(),returncode=child.returncode,launch=str(receipt.relative_to(ROOT)),log=str(log.relative_to(ROOT)))
        self.history.append(record);atomic_json(OUT/'stages.json',self.history)
        self.update(state='stage_complete' if child.returncode==0 else 'engineering_failure',child_pid=None,child_start_tick=None)
        if child.returncode:raise RuntimeError(name+' failed: '+log.read_text()[-2500:])
        if code!=source_identity():raise RuntimeError('Scientific source changed while worker was running; review loaded code before continuing')
    def command(self,cfile,op,stage,extra=(),name=None):
        c=load_config(cfile)
        self.run(name or Path(c['output']).name+'_'+stage+'_'+op,'tools.tight_project',[op,'--method',c['method'],'--config',cfile,'--stage',stage,*extra],path(c['output'])/('progress.json' if stage=='frontend' else 'backend_progress.json'))
    def train_to(self,cfile,stage,epoch):
        c=load_config(cfile);n=len(Pool(c['manifest']).ids('train'));n=min(n,c.get('smoke_trajectories',n));steps=n if stage=='backend' else math.ceil(n/c['effective_batch']);remaining=epoch*steps-state(c,stage)['updates']
        if remaining>0:
            extra=['--max-updates',remaining];weight=path(c['output'])/(stage+'.pt')
            if weight.exists():extra+=['--resume',weight]
            self.command(cfile,'train',stage,extra,name=Path(c['output']).name+'_'+stage+f'_to_{epoch:04d}')
        assert state(c,stage)['updates']>=epoch*steps
    def evaluate(self,cfile,stage,epoch):
        c=load_config(cfile);directory=path(c['output'])/EVALUATION_DIRECTORY/f'{stage}_epoch_{epoch:04d}'
        front=frontend_path(c);back=path(c['output'])/f'backend_epoch_{epoch:04d}.pt' if stage=='backend' else None
        if not (directory/'result.json').exists():
            extra=['--full-episode','--evaluation-cohort','expanded','--num-envs',self.plan['evaluation_lanes'],'--evaluation-output',directory,'--checkpoint',front]
            extra+=['--backend-checkpoint',back] if back else ['--frontend-only']
            self.command(cfile,'evaluate',stage,extra,name=Path(c['output']).name+'_'+stage+f'_expanded_v3_{epoch:04d}')
        if back:verified_result(directory/'result.json',c['method'],front,back)
        if not (directory/'offline.json').exists():self.command(cfile,'evaluate',stage,['--checkpoint',back or front,'--metrics-output',directory/'offline.json'],name=Path(c['output']).name+'_'+stage+f'_offline_{epoch:04d}')
        return directory/'result.json'
    def select(self,cfile):
        c=load_config(cfile);front=frontend_path(c);candidates=[]
        for epoch in (10,30,60):
            result=path(c['output'])/EVALUATION_DIRECTORY/f'backend_epoch_{epoch:04d}/result.json';back=path(c['output'])/f'backend_epoch_{epoch:04d}.pt'
            value=verified_result(result,c['method'],front,back);candidates.append((rank(value,epoch),epoch,result,back))
        _,epoch,result,back=max(candidates)
        return dict(config=str(cfile),frontend=str(front.relative_to(ROOT)),frontend_sha256=sha256(front),backend=str(back.relative_to(ROOT)),backend_sha256=sha256(back),selected_backend_epoch=epoch,evaluation=str(result.relative_to(ROOT)),evaluation_sha256=sha256(result))
    def supplement(self,method,selection):
        audit=json.loads((OUT/'historical_pool_audit.json').read_text());assert audit['added_valid_ticks']>0
        manifest=audit['qualified_manifest'];assert sha256(manifest)==audit['qualified_manifest_sha256']
        c=copy.deepcopy(load_config(selection['config']));c.pop('frontend_reuse',None)
        original=json.loads(path(c['statistics']).read_text());stats=path(manifest).parent/(method+'_statistics.json')
        value=dict(original,manifest_sha256=sha256(manifest),source='frozen base training statistics; historical B corrections only')
        if stats.exists():assert json.loads(stats.read_text())==value
        else:atomic_json(stats,value)
        c.update(manifest=manifest,statistics=str(stats.relative_to(ROOT)),output='outputs/'+method+'_historical01_v2',epochs=8,backend_epochs=60,milestones=[8],backend_milestones=[10,30,60],warm_start=dict(selection,optimizer='reset; original AdamW parameters',ema='selected EMA with preserved age'))
        f=OUT/(method+'_historical01_v2_config.json')
        if f.exists():assert load_config(f)==c
        else:atomic_json(f,c)
        return str(f.relative_to(ROOT))
    def acceptance(self):
        matrix=json.loads((OUT/'acceptance_matrix.json').read_text()) if (OUT/'acceptance_matrix.json').exists() else {}
        for method in METHODS:
            if matrix.get(method,{}).get('passed'):continue
            c=copy.deepcopy(load_config('configs/'+method+'.json'))
            c.update(output='outputs/matched_a1a2b_20261208/acceptance/'+method,formal=False,smoke_trajectories=2,backend_smoke_ticks=192,checkpoint_updates=1)
            file=OUT/(method+'_acceptance_config.json')
            if file.exists():assert load_config(file)==c
            else:atomic_json(file,c)
            cfile=str(file.relative_to(ROOT))
            if not (path(c['output'])/'short_frontend_receipt.json').exists():self.run(method+'_short_frontend','tools.tight_a1a2b_smoke',['--config',cfile])
            current=state(c,'backend')['updates']
            if current<2:
                extra=['--max-updates',2-current]
                if current:extra+=['--resume',path(c['output'])/'backend.pt']
                self.command(cfile,'train','backend',extra,name=method+'_short_backend')
            # Resume one further update from the actual saved optimizer and RNG.
            if state(c,'backend')['updates']==2:self.command(cfile,'train','backend',['--resume',path(c['output'])/'backend.pt','--max-updates',1],name=method+'_short_backend_resume')
            for trajectory in (Pool().ids('train')[0],'r02_B_layout10_train_28817011_phase_early'):
                self.run(method+'_real96_'+trajectory,'tools.tight_dual_acceptance',['--config',cfile,'--ticks',96,'--trajectory',trajectory])
            self.command(cfile,'evaluate','backend',['--closed-loop','--ticks',96],name=method+'_native_wiring96')
            matrix[method]=dict(passed=True,config=cfile,frontend_short_updates=2,backend_short_updates=3,recorded_replays=2,ticks_per_replay=96,native_wiring=json.loads((path(c['output'])/'wiring/result.json').read_text()),formal_initialization='excluded; isolated disposable updates')
            atomic_json(OUT/'acceptance_matrix.json',matrix)
        self.update(state='acceptance_complete',task='three-method real-data gates complete')

    def formal(self):
        matrix=json.loads((OUT/'acceptance_matrix.json').read_text())
        assert all(matrix[m]['passed'] for m in METHODS),'All real-data gates required'
        assert json.loads((OUT/'base_data_audit.json').read_text())['manifest_sha256']==sha256('data/current/manifest.json')
        budgets=dict(base_frontend_updates=3780,base_backend_updates=7500,supplement_frontend_updates=520,supplement_backend_updates=7800,base_source_actions=26165,supplement_source_actions=26880,base_frontend_exposure_per_source=60,supplement_frontend_exposure_per_source=8,backend_normalization='one full trajectory/update; valid ticks normalized per trajectory',plan_sha256=sha256('configs/matched_a1a2b_research.json'))
        atomic_json(OUT/'registered_budgets.json',budgets)
        self.update(state='formal_started',task='registered budgets')
        for method in METHODS:
            cfile='configs/'+method+'.json';c=load_config(cfile)
            if method=='visual_history_a2':self.train_to(cfile,'frontend',60)
            if method!='visual_history_b':self.command(cfile,'prepare','backend')
            for epoch in (10,30,60):
                if method!='visual_history_b':self.train_to(cfile,'backend',epoch)
                self.evaluate(cfile,'backend',epoch)
            if method!='visual_history_a1':self.evaluate(cfile,'frontend',60)
            else:self.command(cfile,'evaluate','frontend',['--metrics-output',OUT/'A1_state_prediction.json'],name='A1_state_prediction')
        selections={m:self.select('configs/'+m+'.json') for m in METHODS};atomic_json(OUT/'base_selection.json',selections)
        for method in METHODS:
            cfile=self.supplement(method,selections[method]);self.train_to(cfile,'frontend',8);self.command(cfile,'prepare','backend')
            for epoch in (10,30,60):self.train_to(cfile,'backend',epoch);self.evaluate(cfile,'backend',epoch)
            if method!='visual_history_a1':self.evaluate(cfile,'frontend',8)
            else:self.command(cfile,'evaluate','frontend',['--metrics-output',OUT/'A1_supplement_state_prediction.json'],name='A1_supplement_state_prediction')
        atomic_json(OUT/'supplement_selection.json',{m:self.select(str((OUT/(m+'_historical01_v2_config.json')).relative_to(ROOT))) for m in METHODS})
        self.update(state='training_and_evaluation_complete',task='final audit and cleanup remain')

def main():
    p=argparse.ArgumentParser();p.add_argument('operation',choices=['formal','acceptance','all','evidence']);a=p.parse_args();owner=Owner()
    def stop(sig,frame):raise KeyboardInterrupt('Owner stopped at last durable state')
    for sig in (signal.SIGTERM,signal.SIGHUP):signal.signal(sig,stop)
    try:
        if a.operation in ('acceptance','all'):owner.acceptance()
        if a.operation=='evidence':
            owner.run('B_compatibility','tools.tight_a1a2b_compatibility',[])
            owner.run('A1_loss_evidence','tools.tight_a1a2b_loss_evidence',['--config','configs/visual_history_a1.json'])
            owner.run('A2_loss_evidence','tools.tight_a1a2b_loss_evidence',['--config',str((OUT/'visual_history_a2_acceptance_config.json').relative_to(ROOT))])
            owner.update(state='evidence_complete')
        if a.operation in ('formal','all'):owner.formal()
    except BaseException as e:
        owner.update(state='engineering_failure',error=repr(e));raise
    finally:
        if owner.child and owner.child.poll() is None:
            os.killpg(owner.child.pid,signal.SIGTERM);owner.child.wait(timeout=30)
        owner.update(child_pid=None,child_start_tick=None,owner_exited=True)

if __name__=='__main__':main()
