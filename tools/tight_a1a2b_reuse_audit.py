"""Prove original hard-coded A loss equals configured A1 on identical real inputs."""
import json,subprocess,sys,types,torch
from visuotactile.dual_data import Pool,path,sha256,atomic_json
from visuotactile.dual_training import load_config,load_frontend,statistics
from visuotactile.dual_temporal import action_windows,overlap_weights
from visuotactile.visual_history_a.objective import ReachedObjective,slice_context,ACCEPTANCE

def run():
    torch.set_num_threads(2);c=load_config('configs/visual_history_a1.json');pool=Pool();tr=pool.trajectory(pool.ids('train')[0]);a,w,_=overlap_weights(tr.data,12)
    name='visuotactile.visual_history_a._original_objective_audit';old=types.ModuleType(name);old.__package__='visuotactile.visual_history_a';sys.modules[name]=old
    source=subprocess.check_output(['git','show','72d99b00:visuotactile/visual_history_a/objective.py'],text=True);exec(compile(source,'72d99b00:objective.py','exec'),old.__dict__)
    previous=old.ReachedObjective(tr.metadata);current=ReachedObjective(tr.metadata,c['loss'])
    oldctx=previous.visit(tr,a,w,seed=c['seed'],epoch=7,visit=7);newctx=current.visit(tr,a,w,seed=c['seed'],epoch=7,visit=7)
    for key in ('index','fk_weight','selected','importance','weight'):assert torch.equal(oldctx[key],newctx[key]),key
    phase=newctx['context']['sampling_phase'][a];selected=newctx['selected'][:,0];rows=[];stats=statistics(c);scale=torch.tensor(stats['action_scale']);offset=torch.tensor(stats['action_offset'])
    generator=torch.Generator().manual_seed(10891)
    for p in phase.unique():
        choices=((phase==p)&selected).nonzero()
        if not len(choices):continue
        i=int(choices[0]);_,valid,ix=action_windows(tr.data,a[i:i+1],12);truth=tr.data['q_reached'][ix.clamp_max(len(tr)-1)]
        x=(truth*scale+offset+torch.randn(truth.shape,generator=generator)*.02).requires_grad_()
        before,bparts=previous.loss(x,truth,valid,scale,offset,old.slice_context(oldctx,i,i+1));after,aparts=current.loss(x,truth,valid,scale,offset,slice_context(newctx,i,i+1))
        bg=torch.autograd.grad(before,x,retain_graph=True)[0];ag=torch.autograd.grad(after,x)[0]
        assert torch.equal(before,after) and torch.equal(bg,ag) and bparts==aparts
        rows.append(dict(anchor=int(a[i]),phase=int(p),weighted_loss=float(after.detach()),max_gradient_difference=0.,parts=aparts))
    checkpoint=torch.load(path(c['frontend_reuse']['frontend']),map_location='cpu',weights_only=False)
    exposures=checkpoint['exposure'];count=0
    for i in pool.ids('train'):
        m=pool.records[i]['supervision_mask'];e=exposures[i]
        assert (e['first_slot'][m]==60).all() and (e['optimizer_updates'][m]==60).all()
        assert (e['first_slot'][~m]==0).all() and (e['geometry_coefficient'][~m]==0).all()
        torch.testing.assert_close(e['action_coefficient'][m],torch.full_like(e['action_coefficient'][m],60*63/26165),rtol=1e-6,atol=1e-8)
        count+=int(m.sum())
    assert count==26165 and checkpoint['updates']==3780 and checkpoint['epoch']==60
    result=dict(reference_commit='72d99b00',frontend_sha256=sha256(c['frontend_reuse']['frontend']),original_identity=checkpoint['identity'],new_model_version=c['model_version'],statistic_sha256=sha256(c['statistics']),EMA_updates=checkpoint['updates'],all_supervised_sources_each_60_updates=True,all_original_default_loss_values_and_output_gradients_exact=True,source_weight='63/26165 per complete source visit, 60 visits',rows=rows,calibration_sha256=sha256(ACCEPTANCE),calibration_scope='original hand soft-hinge geometry coefficient retained; old six-state calibration used prior fit reduction, not re-calibrated for this global source objective; current gradient ratios measured separately',reuse_reason='same actual z, geometry rules, train pool, H12/K3 window; previously hard-coded defaults numerically identical to configured values')
    atomic_json('outputs/matched_a1a2b_20261208/A1_frontend_reuse_audit.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ('rows','original_identity')}))
if __name__=='__main__':run()
