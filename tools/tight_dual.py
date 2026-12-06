"""Two independent methods through the project's common entry point."""
import argparse,json
from visuotactile.dual_training import load_config,prepare,train,evaluate,evaluate_backend,prepare_backend

def main(argv=None):
    p=argparse.ArgumentParser(__doc__);p.add_argument('operation',choices=['prepare','train','evaluate'])
    p.add_argument('--method',choices=['implicitrdp_fp','visual_history_b'],required=True)
    p.add_argument('--config');p.add_argument('--resume');p.add_argument('--checkpoint')
    p.add_argument('--stage',choices=['frontend','backend'],default='frontend');p.add_argument('--max-updates',type=int)
    p.add_argument('--compile-backend',choices=['inductor','eager']);p.add_argument('--device',default='cuda');p.add_argument('--ticks',type=int);p.add_argument('--closed-loop',action='store_true')
    p.add_argument('--full-episode',action='store_true');p.add_argument('--evaluation-cohort',choices=['all','train','development'],default='all')
    p.add_argument('--num-envs',type=int,default=1);p.add_argument('--evaluation-output');p.add_argument('--backend-checkpoint');p.add_argument('--frontend-only',action='store_true')
    a=p.parse_args(argv);c=load_config(a.config or f'configs/{a.method}.json')
    if c['method']!=a.method:p.error('Config/method mismatch')
    if a.compile_backend:c['compile_backend']=a.compile_backend
    if a.operation=='prepare':
        result=prepare_backend(c,a.device) if a.stage=='backend' else prepare(c)
        result={k:v for k,v in result.items() if k!='statistics'}
    elif a.operation=='train':result=train(c,resume=a.resume,max_updates=a.max_updates,stage=a.stage,device=a.device)
    elif a.full_episode:
        if a.ticks is not None:p.error('--full-episode uses native terminal conditions; do not provide --ticks')
        from visuotactile.dual_evaluation import full_evaluation
        result=full_evaluation(c,checkpoint=a.checkpoint,backend_checkpoint=a.backend_checkpoint,device=a.device,
            cohort=a.evaluation_cohort,num_envs=a.num_envs,output=a.evaluation_output,frontend_only=a.frontend_only)
    elif a.closed_loop:
        from visuotactile.dual_deployment import closed_loop
        result=closed_loop(c,checkpoint=a.checkpoint,ticks=a.ticks or 16,device=a.device)
    else:result=(evaluate_backend if a.stage=='backend' else evaluate)(c,checkpoint=a.checkpoint,device=a.device,limit=a.ticks)
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
