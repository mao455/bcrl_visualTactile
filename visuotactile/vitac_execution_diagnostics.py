"""Teacher-history error attribution, explicitly distinct from V tracking."""
from pathlib import Path
import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader
from .vitac_data import PoolDataset,read_json
from .vitac_execution import BlockExecution
from .vitac_model import make_model
from .vitac_training import seed_all,sha,batch_to
from .position_control import project_processed_position_targets
from .training_resources import atomic_json


def quantiles(x):
    a=np.asarray(x)
    return {name:float(v) for name,v in zip(['p0','p50','p95','p100'],np.quantile(a,[0,.5,.95,1]))}|dict(mean=float(a.mean()),n=int(a.size))


def offline(root,checkpoint,label):
    root=Path(root);out=root/'offline'/label;out.mkdir(parents=True,exist_ok=False)
    records=torch.load(root/'data/records.pt',map_location='cpu',weights_only=False)
    stats=read_json(root/'data/normalization.json')
    corrected={k:r for k,r in records.items() if 'tight_full_curve_20261127_01' in r['entry']['path']}
    validation={k:r for k,r in records.items() if r['entry']['split']=='validation'}
    assert len(corrected)==24 and sum(int(r['legal'].sum()) for r in corrected.values())==7698 and len(validation)==6
    adapter=read_json('configs/vitacformer_execution_evaluation.json')['baseline']['execution_adapter']
    seed_all(1);saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    model=make_model(saved['config'].get('decoder_readout',0)).cuda().eval();model.load_state_dict(saved['model'])
    arrays={};representatives=[];counts={}
    for split,group in [('corrected24_train',corrected),('validation6',validation)]:
        errors={key:[] for key in ['ideal_author','ideal_real','ideal_slot0','model_slot0','model_author','model_real','project_author','project_real','expert_actual_tracking']}
        prefix={key:[] for key in errors}
        first={key:[] for key in ['ideal_author','ideal_real','ideal_slot0','model_slot0','model_author','model_real']}
        for identity,r in group.items():
            ds=PoolDataset({identity:r},stats,root/'data/rgb180x320',r['entry']['split'])
            # All legal anchors have complete real histories, including padded past arrivals.
            predicted=[]
            with torch.inference_mode():
                for raw in DataLoader(ds,batch_size=16,num_workers=0):
                    b=batch_to(raw);a,_,(mu,logvar),_=model(b['qpos'],b['image'],None,b['tactile'],use_gt_tactile=False)
                    assert mu is None and logvar is None
                    predicted.extend(a.float().cpu().numpy()*np.asarray(stats['actions']['std'],np.float32)+np.asarray(stats['actions']['mean'],np.float32)+raw['q_t'].numpy()[:,None,:])
            indices=[a for _,a in ds.anchors];blocks=dict(zip(indices,predicted))
            with h5py.File(r['entry']['path']) as f:
                g=f['episodes'][r['entry']['episode']+'/transition']
                previous=g['target_before_rad'][:];reached=g['diagnostics_after/joint_position_rad'][:]
            ideal_a=BlockExecution();ideal_r=BlockExecution(dict(mode='real_history'))
            model_a=BlockExecution();model_r=BlockExecution(dict(mode='real_history'))
            limits=torch.tensor(r['joint_limits'],dtype=torch.float32)[None]
            for tick in range(len(r['time'])):
                if tick not in blocks:continue
                if tick%6==0:
                    future=r['u'][np.minimum(tick+np.arange(100),len(r['time'])-1)]
                    ideal_a.query(tick,future);ideal_r.query(tick,future)
                    model_a.query(tick,blocks[tick]);model_r.query(tick,blocks[tick])
                values=dict(ideal_author=ideal_a.action(tick),ideal_real=ideal_r.action(tick),ideal_slot0=r['u'][tick],
                    model_slot0=blocks[tick][0],model_author=model_a.action(tick),model_real=model_r.action(tick))
                for key in ('author','real'):
                    values['project_'+key]=project_processed_position_targets(torch.tensor(values['model_'+key])[None],torch.tensor(previous[tick])[None],limits,adapter)[0].numpy()
                values['expert_actual_tracking']=reached[tick]
                for key,value in values.items():
                    errors[key].append(np.abs(value-r['u'][tick]))
                    if tick<=96:prefix[key].append(np.abs(value-r['u'][tick]))
                    if tick==0 and key in first:first[key].append(np.abs(value-r['u'][tick]))
                if len(representatives)<40 and tick in (0,1,6,48,96):
                    representatives.append(dict(split=split,identity=identity,tick=tick,expert_command_rad=r['u'][tick].tolist(),
                        source_q_before_rad=r['q'][tick].tolist(),source_q_after_rad=reached[tick].tolist(),
                        source_actuator_before_rad=previous[tick].tolist(),**{key:value.tolist() for key,value in values.items()}))
            counts[identity]=dict(split=split,legal_anchors=len(ds),compared_ticks=len(r['time']))
        for key,value in errors.items():arrays[split+'_'+key]=np.asarray(value)
        for key,value in prefix.items():arrays[split+'_prefix0to96_'+key]=np.asarray(value)
        for key,value in first.items():arrays[split+'_tick0_'+key]=np.asarray(value)
    summary={key:{part:quantiles(value[:,s]) for part,s in [('arm_rad',slice(0,7)),('hand_rad',slice(7,29))]} for key,value in arrays.items()}
    np.savez_compressed(out/'error_inputs.npz',**arrays)
    atomic_json(out/'summary.json',dict(checkpoint=str(checkpoint),sha256=sha(checkpoint),counts=counts,errors=summary,
        unit='rad absolute error; all legal ticks and tick0 separately; representatives include0/1/6/48/96',source_tracking_policy='Original expert generated each saved record; these joint positions are not V tracking',
        projection_reference='Original expert actuator target before each saved tick; offline counterfactual only',
        modalities='same causal real RGB/proprio/force, prior z0 and predicted tactile; no posterior or future input'))
    atomic_json(out/'representatives.json',representatives)
    atomic_json(out/'complete.json',dict(passed=True,utc=__import__('time').time(),policy_updates=0))
