import copy,json
from pathlib import Path
import pytest,torch
from tools.tight_ab_audit import config_difference
from visuotactile.dual_temporal import action_windows,overlap_weights
from visuotactile.visual_history_a.objective import slice_context

def test_matched_config_and_forbidden_architecture_drift():
    a=json.loads(Path('configs/visual_history_a.json').read_text());b=json.loads(Path('configs/visual_history_b.json').read_text())
    assert set(config_difference(a,b))=={'method','model_version','statistics','output','frontend_target','loss'}
    a['effective_batch']=3
    with pytest.raises(ValueError):config_difference(a,b)

def test_global_source_weight_long_short_microbatch_tail():
    records=[]
    for n,start in [(19,0),(31,27),(8,5)]:
        records.append(dict(time=torch.arange(n),u=torch.zeros(n,29),supervision_mask=torch.arange(n)>=start,control_segment=torch.zeros(n,dtype=torch.long)))
    total=sum(int(r['supervision_mask'].sum()) for r in records);denominator=total/2
    for r in records:
        a,w,_=overlap_weights(r,12);mass=torch.zeros(len(r['time']),dtype=torch.float64)
        for j in range(0,len(a),7):
            _,v,ix=action_windows(r,a[j:j+7],12);ww=w[j:j+7]
            mass.scatter_add_(0,ix[v],ww[v].double()/denominator)
        assert torch.allclose(mass[r['supervision_mask']],torch.full_like(mass[r['supervision_mask']],1/denominator),atol=1e-8)
        assert not mass[~r['supervision_mask']].any()

def test_geometry_slice_keeps_context_separate_from_inputs():
    full={'context':{'pose':torch.ones(20,7)},'index':torch.arange(36).reshape(3,12),'weight':torch.ones(3,12),'objective':object()}
    small=slice_context(full,1,2)
    assert small['context'] is full['context'] and small['index'].shape==(1,12)

def test_fp_cancel_guard():
    from visuotactile.research_control import require_method_enabled
    with pytest.raises(RuntimeError,match='cancelled'):require_method_enabled('implicitrdp_fp')
    require_method_enabled('visual_history_a');require_method_enabled('visual_history_b')

def test_expanded_paired_no_sealed():
    from visuotactile.dual_evaluation import specifications
    rows=specifications('expanded');dev=[v for v in rows if v['cohort']=='development']
    assert len(dev)==32 and len({v['identity'] for v in rows})==36
    assert not any(291203200<=v['seed']<=291203231 for v in rows)

def test_unknown_is_not_illegal_or_physical_failure():
    from visuotactile.dual_evaluation import summarize,failure_stage
    row=dict(identity='missing',cohort='development',legal=None,technical_unknown=True)
    row['failure_stage']=failure_stage(row)
    summary=summarize([row])['development']
    assert summary['technical_unknown']==1 and summary['illegal']==0 and summary['legal']==0
    assert row['failure_stage']=='technical_unknown'

def test_shared_selection_never_uses_training_success_for_ranking():
    from tools.tight_ab_selection import rank
    a=dict(episodes=[dict(cohort='development',legal=True,strict_success=True),dict(cohort='train',legal=True,strict_success=False)])
    b=dict(episodes=[dict(cohort='development',legal=True,strict_success=False,held12=True),dict(cohort='train',legal=True,strict_success=True)])
    assert rank(a,60)>rank(b,30)
    assert rank(a,30)>rank(a,60)

def test_a_auxiliary_microbatch_global_reduction_and_rng_real_source():
    from visuotactile.dual_data import Pool
    from visuotactile.visual_history_a.objective import ReachedObjective,slice_context
    pool=Pool();tr=pool.trajectory(pool.ids('train')[0]);objective=ReachedObjective(tr.metadata)
    anchors,weights,_=overlap_weights(tr.data,12)
    context=objective.visit(tr,anchors,weights,seed=19,epoch=0,visit=0)
    repeat=objective.visit(tr,anchors,weights,seed=19,epoch=0,visit=0)
    later=objective.visit(tr,anchors,weights,seed=19,epoch=1,visit=1)
    assert torch.equal(context['selected'],repeat['selected']) and not torch.equal(context['selected'],later['selected'])
    # Four real contact anchors; same predicted tensor, no resampled diffusion.
    start=65;end=69;_,valid,ix=action_windows(tr.data,anchors[start:end],12)
    truth=tr.data['q_reached'][ix.clamp_max(len(tr)-1)];x=(truth+.001).clone().requires_grad_()
    value=slice_context(context,start,end);mass=(value['weight']*valid).sum()
    full,_=objective.loss(x,truth,valid,torch.ones(29),torch.zeros(29),value)
    full.backward();gradient=x.grad.clone();x.grad=None
    total=0.
    for j in range(4):
        sub=slice_context(value,j,j+1);v,_=objective.loss(x[j:j+1],truth[j:j+1],valid[j:j+1],torch.ones(29),torch.zeros(29),sub)
        weighted=v*(sub['weight']*valid[j:j+1]).sum()/mass
        weighted.backward();total+=float(weighted.detach())
    assert abs(total-float(full))<1e-8
    torch.testing.assert_close(x.grad,gradient,rtol=2e-5,atol=1e-8)
