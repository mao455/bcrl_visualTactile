"""Concrete source/runtime/shape/statistic/cache/checkpoint evidence table."""
import json,time,torch
from visuotactile.dual_data import path,sha256,atomic_json,Pool
from visuotactile.dual_training import load_config,make_model,frontend_path,statistics
from visuotactile.visual_history_b.feedback import new_feedback
OUT=path('outputs/matched_a1a2b_20261208')

def location(file,needle):
    p=path(file)
    return dict(path=file,line=next(i+1 for i,line in enumerate(p.read_text().splitlines()) if needle in line),sha256=sha256(p))

def run():
    torch.set_num_threads(2);rows=[]
    for method in ('visual_history_a1','visual_history_a2','visual_history_b'):
        c=load_config('configs/'+method+'.json');model=make_model(c);rear=new_feedback(statistics(c),method=method)
        front=frontend_path(c);back=path(c['output'])/'backend.pt';cache=list((path(c['output'])/'nominal').glob('*.pt'));cache_example=None
        if cache:
            value=torch.load(cache[0],map_location='cpu',weights_only=False,mmap=True)
            cache_example=dict(path=str(cache[0]),identity=value['identity'],plans_shape=list(value['plans'].shape),joint_predictions_shape=list(value['joint_predictions'].shape) if value.get('joint_predictions') is not None else None)
        rows.append(dict(method=method,model_version=c['model_version'],frontend_runtime=type(model).__module__+'.'+type(model).__name__,backend_runtime=type(rear).__module__+'.'+type(rear).__name__,frontend_shape=['batch',12,model.output_dim],backend_plan_shape=['batch','ticks',12,29],output_command_shape=['lanes',29],joint_order='7 arm + 22 hand, rad',frontend_label='z' if method.endswith('a1') else ('concat(y,z)' if method.endswith('a2') else 'y'),frontend_loss='state arm/hand equal + configured geometry' if method.endswith('a1') else ('command arm/hand equal + state arm/hand equal + geometry on state only' if method.endswith('a2') else 'command arm/hand equal'),backend_loss=rear.loss_contract,control=rear.architecture(),statistics=c['statistics'],statistics_sha256=sha256(c['statistics']),statistic_dimensions={k:len(v) for k,v in statistics(c).items()},frontend_path=str(front),frontend_sha256=sha256(front) if front.exists() else None,backend_path=str(back),backend_sha256=sha256(back) if back.exists() else None,backend_status='exists; see progress for completed epochs' if back.exists() else 'not yet trained',cache_example=cache_example,source=dict(raw=location('visuotactile/dual_data.py','class Trajectory'),training=location('visuotactile/dual_training.py','def train('),nominal=location('visuotactile/dual_training.py','def nominal('),backend=location('visuotactile/visual_history_b/feedback.py','def new_feedback'),composition=location('visuotactile/models/native_dp.py','def compose_chain'),deployment=location('visuotactile/dual_deployment.py','def act('),receipt=location('visuotactile/dual_deployment.py','def observe_execution'))))
        del model,rear
    atomic_json(OUT/'architecture_trace.json',dict(utc=time.time(),rows=rows,mask='invalid plan tail and student/handoff target gradients zero; counterexamples in test_a1_independent_control.py / test_a2_joint_prediction.py / test_a1a2b_routing.py',manifest_sha256=sha256('data/current/manifest.json')))
    print(json.dumps([dict(method=r['method'],frontend_shape=r['frontend_shape'],backend_status=r['backend_status']) for r in rows]))
if __name__=='__main__':run()
