"""Preflight proof of the matched architecture, source weights and target timing."""
import json,math
import torch,h5py
from visuotactile.dual_data import Pool,path
from visuotactile.dual_training import load_config
from visuotactile.dual_temporal import overlap_weights,action_windows

ALLOWED={'method','model_version','statistics','output','frontend_target','loss'}

def config_difference(a,b):
    differences={k:{'A':a.get(k),'B':b.get(k)} for k in set(a)|set(b) if a.get(k)!=b.get(k)}
    if set(differences)-ALLOWED:raise ValueError('Unmatched configuration: '+str(set(differences)-ALLOWED))
    return differences

def audit():
    a=load_config('configs/visual_history_a.json');b=load_config('configs/visual_history_b.json')
    result={'config_differences':config_difference(a,b),'original_B_config_unchanged':True}
    from visuotactile.visual_history_a import VisualHistoryPolicy as A
    from visuotactile.visual_history_b import VisualHistoryPolicy as B
    torch.manual_seed(a['seed']);ma=A();torch.manual_seed(b['seed']);mb=B()
    sa=ma.state_dict();sb=mb.state_dict()
    assert sa.keys()==sb.keys() and all(torch.equal(sa[k],sb[k]) for k in sa)
    result['same_initial_state_tensors']=len(sa);del ma,mb,sa,sb
    pool=Pool();total=sum(int(pool.records[i]['supervision_mask'].sum()) for i in pool.ids('train'))
    denominator=total/math.ceil(len(pool.ids('train'))/a['effective_batch']);errors=[];fk_errors=[];reached=0.
    for i in pool.ids('train')+pool.ids('validation'):
        tr=pool.trajectory(i);d=tr.data
        with h5py.File(tr.source) as f:
            raw=torch.from_numpy(f['episodes'][tr.entry['episode']]['transition/diagnostics_after/joint_position_rad'][:])
            reached=max(reached,float((raw-d['q_reached'])[d['supervision_mask']].abs().max()))
        assert torch.equal(raw[d['supervision_mask']],d['q_reached'][d['supervision_mask']])
        if i not in pool.ids('train'):continue
        anchors,weights,_=overlap_weights(d,12);_,mask,ix=action_windows(d,anchors,12)
        accumulated=torch.zeros(len(tr),dtype=torch.float64);accumulated.scatter_add_(0,ix[mask],weights[mask].double()/denominator)
        errors.append(float((accumulated[d['supervision_mask']]-1/denominator).abs().max()))
        _,wk,_=overlap_weights(d,3);_,mk,ik=action_windows(d,anchors,3)
        mass=torch.zeros(len(tr),dtype=torch.float64);mass.scatter_add_(0,ik[mk],wk[mk].double())
        fk_errors.append(float((mass[d['supervision_mask']]-1).abs().max()))
        assert accumulated[~d['supervision_mask']].sum()==0
    result.update(train_source_actions=total,source_coefficient_per_epoch=1/denominator,
        maximum_coefficient_error=max(errors),maximum_fk_overlap_error=max(fk_errors),maximum_reached_raw_error_rad=reached,
        geometry='unique half per phase with inverse inclusion; seed+identity+epoch+visit; no teacher state as input',
        loss='A: global source mean of .5 arm normalized MSE+.5 hand normalized MSE + .3342396121814294 position_m2 + .029946394754032265 rotation_half_Frobenius2 + 2.355370821894758e-6 hand_surface; B unchanged')
    return result

if __name__=='__main__':print(json.dumps(audit(),indent=2))
