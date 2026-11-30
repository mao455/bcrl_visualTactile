"""Real-record offline/live preprocessing parity through the deployment interface."""
from pathlib import Path
from unittest.mock import patch
import h5py
import numpy as np
import torch
from .vitac_data import PoolDataset,read_json,image_tensor
from .vitac_controller import NativeLane
from .training_resources import atomic_json


class InputProbe:
    """Captures actual normalized policy inputs, without fitting any weights."""
    def __call__(self,q,image,env,tactile,**kwargs):
        self.last=dict(qpos=q.clone(),image=image.clone(),tactile=tactile.clone())
        return torch.zeros(1,100,29),None,(None,None),torch.zeros(1,18,30)


def input_parity(root,execution=None):
    root=Path(root);records=torch.load(root/'records.pt',map_location='cpu',weights_only=False)
    stats=read_json(root/'normalization.json');baseline=read_json('configs/vitacformer_evaluation.json')['baseline']
    full=next((k,r) for k,r in records.items() if r['entry']['split']=='train' and 'takeover_tick' not in r['entry'])
    correction=next((k,r) for k,r in records.items() if r['entry']['split']=='train' and 'takeover_tick' in r['entry'])
    selected=[('complete_demonstration',full,42),
              ('actual_takeover',correction,int(np.flatnonzero(correction[1]['legal'])[0]+5)//6*6),
              ('short_terminal_chunk',full,(len(full[1]['time'])-1)//6*6)]
    rows=[]
    for category,(identity,r),anchor in selected:
        assert r['legal'][anchor]
        ds=PoolDataset({identity:r},stats,root/'rgb180x320','train');sample=ds[ds.anchors.index((identity,anchor))]
        if execution and execution.get('planning_hz')==60 and anchor+1<len(r['time']):
            anchor+=1;sample=ds[ds.anchors.index((identity,anchor))]
        probe=InputProbe();live=NativeLane(probe,stats,torch.tensor(r['joint_limits'],dtype=torch.float32),baseline['execution_adapter'],'cpu',execution=execution)
        with h5py.File(r['entry']['path']) as f,patch('torch.cuda.synchronize',lambda:None):
            raw=f['episodes'][r['entry']['episode']]['frames/rgb_u8']
            for a in range(anchor+1):
                packet=dict(step_id=torch.tensor([a]),episode_id=torch.tensor([0]),time_s=torch.tensor([r['time'][a]],dtype=torch.float64),
                    contact_time_s=torch.from_numpy(r['force_time'][a*2:a*2+2].copy())[None],
                    contact_substeps_local_N=torch.from_numpy(r['force'][a*2:a*2+2].reshape(2,5,3).copy())[None],
                    contact_valid=torch.tensor([r['force_valid'][a*2]]),image=torch.from_numpy(raw[a])[None],
                    camera_valid=torch.from_numpy(r['camera_valid'][a].copy())[None],camera_time_s=torch.from_numpy(r['camera_time'][a].copy())[None],
                    actuator_target_rad=torch.from_numpy(r['q'][a].copy())[None])
                live.observe(packet,dict(joint_position_rad=torch.from_numpy(r['q'][a].copy())[None]),0)
        errors={k:float((probe.last[k]-((image_tensor(sample[k][None])) if k=='image' else sample[k].reshape(1,-1))).abs().max()) for k in ('qpos','image','tactile')}
        assert max(errors.values())==0,(category,errors)
        rows.append(dict(category=category,identity=identity,anchor=anchor,time_s=float(r['time'][anchor]),errors=errors,
                         legal_action_slots=int(sample['action_valid'].sum()),legal_future_force_slots=int(sample['future_valid'].sum())))
    atomic_json(root/('live_offline_input_parity60.json' if execution and execution.get('planning_hz')==60 else 'live_offline_input_parity.json'),dict(passed=True,rows=rows,
        scope='Actual raw source RGB, pre-action q, 120Hz local force and timestamps replayed through NativeLane.observe and compared with actual PoolDataset; CPU input probe only; no policy weights or simulator state changed'))
    return rows



def author_parity(root):
    """Unmodified fixed author native dimensions vs minimal adapter, same state/RNG."""
    import sys, importlib, copy
    from .vitac_model import make_policy,policy_config
    from .vitac_training import seed_all
    original=Path('outputs/diagnostics/vitacformer_migration_20261129_01/upstream_readonly').resolve()
    sys.path[:0]=[str(original),str(original/'detr')]
    native_policy=importlib.import_module('policy').ACTPolicy
    cfg=policy_config(action_dim=58,qpos_dim=348,tactile_dim=120,camera_names=["cam0","cam1","cam2","cam3"])
    seed_all(0);native=native_policy(cfg).cuda().eval()
    seed_all(0);adapted=make_policy(action_dim=58,qpos_dim=348,tactile_dim=120,camera_names=["cam0","cam1","cam2","cam3"]).cuda().eval()
    adapted.load_state_dict(native.state_dict())
    torch.manual_seed(314)
    q=torch.randn(1,348,device='cuda');image=torch.randn(1,4,3,180,320,device='cuda')
    tactile=torch.randn(1,2160,device='cuda');actions=torch.randn(1,100,58,device='cuda')
    future=torch.randn(1,18,120,device='cuda');pad=torch.zeros(1,100,device='cuda',dtype=torch.bool)
    rows=[]
    for teacher in (True,False):
        with torch.no_grad():
            torch.manual_seed(991)
            native_output=native.model(q,image,None,tactile,actions,pad,future,use_gt_tactile=teacher)
            torch.manual_seed(991)
            adapted_output=adapted.model(q,image,None,tactile,actions,pad,future,use_gt_tactile=teacher,tactile_future_valid=~pad[:,:18])
            torch.manual_seed(991)
            native_loss=native(q,image,actions,pad,tactile=tactile,tactile_next=future,use_gt_tactile=teacher)
            torch.manual_seed(991)
            adapted_loss=adapted(q,image,actions,pad,tactile=tactile,tactile_next=future,use_gt_tactile=teacher,tactile_future_valid=~pad[:,:18])
        error=dict(action=float((native_output[0]-adapted_output[0]).abs().max()),tactile=float((native_output[3]-adapted_output[3]).abs().max()))
        error.update({k:float((native_loss[k]-adapted_loss[k]).abs()) for k in native_loss})
        assert max(error.values())<2e-6,error
        rows.append(dict(teacher=teacher,max_errors=error,dropout='eval (disabled identically)',latent_seed=991))
    atomic_json(root/'native_author_parity.json',dict(passed=True,rows=rows,dimensions=dict(action=58,qpos=348,tactile=120,cameras=4),
        unmodified_source=str(original),intentional_differences=['Local dimensions','independent future tactile valid mask','invalid teacher slots use model predictions','normalized dataset batch keys; no Sharpa joint suppression','configurable common head readout'],
        native_all_valid=True))
    del native,adapted;torch.cuda.empty_cache()


def gradients(root):
    from .vitac_model import make_policy,forward
    from .vitac_training import seed_all,dataset,batch_to
    from torch.utils.data import DataLoader,Subset
    ds=dataset(root,'train');batch=batch_to(next(iter(DataLoader(Subset(ds,[30,100]),batch_size=2))))
    rows=[]
    for readout in (0,6):
        seed_all(0);policy=make_policy(readout).cuda().eval()
        for teacher in (True,False):
            policy.zero_grad(set_to_none=True);torch.manual_seed(662)
            values=forward(policy,batch,teacher=teacher)
            (values['l1']+values['l1_tac']).backward()
            norms=[sum(float(p.grad.norm()) for p in layer.parameters() if p.grad is not None) for layer in policy.model.transformer.decoder.layers]
            assert norms[0]>0
            if readout==0:assert all(x==0 for x in norms[1:]),norms
            else:assert all(x>0 for x in norms),norms
            with torch.no_grad():
                torch.manual_seed(662)
                before=policy.model(batch['qpos'],batch['image'],None,batch['tactile'],batch['actions'],~batch['action_valid'],batch['future_tactile'],use_gt_tactile=teacher,tactile_future_valid=batch['future_valid'])
                changed=[]
                # Perturb every native later layer for the original; final for last readout.
                for i in (range(1,7) if readout==0 else [6]):
                    parameter=policy.model.transformer.decoder.layers[i].linear2.bias
                    old=parameter.clone();parameter.add_(torch.linspace(-.2,.2,len(parameter),device='cuda'));changed.append((parameter,old))
                torch.manual_seed(662)
                after=policy.model(batch['qpos'],batch['image'],None,batch['tactile'],batch['actions'],~batch['action_valid'],batch['future_tactile'],use_gt_tactile=teacher,tactile_future_valid=batch['future_valid'])
                error=dict(action=float((before[0]-after[0]).abs().max()),tactile=float((before[3]-after[3]).abs().max()))
                for parameter,old in changed:parameter.copy_(old)
            if readout==0:assert max(error.values())==0,error
            else:assert min(error.values())>1e-5,error
            rows.append(dict(decoder_readout=readout,teacher=teacher,task_gradient_norm_per_layer=norms,perturbation_max_error=error,task_loss='author l1 + l1_tac; excludes KL'))
        # A real author loss backward and author AdamW step, debug only.
        policy.train();policy.zero_grad(set_to_none=True);value=forward(policy,batch,teacher=True);value['loss'].backward();policy.configure_optimizers().step()
        del policy;torch.cuda.empty_cache()
    atomic_json(root/'decoder_gradients.json',dict(passed=True,rows=rows,real_singlehand_optimizer_steps=2,debug_weights_discarded=True,formal_updates=0))


def data_audit(root):
    from .vitac_training import corpus
    records,stats=corpus(root);rows=[]
    full=next((k,r) for k,r in records.items() if r['entry']['split']=='train' and 'takeover_tick' not in r['entry'])
    correction=next((k,r) for k,r in records.items() if r['entry']['split']=='train' and 'takeover_tick' in r['entry'])
    chosen=[('complete',full,42),('takeover',correction,int(np.flatnonzero(correction[1]['legal'])[0])),('short_tail',full,len(full[1]['time'])-3)]
    for label,(identity,r),a in chosen:
        ds=PoolDataset({identity:r},stats,root/'rgb180x320','train');b=ds[ds.anchors.index((identity,a))]
        expected=[]
        for k in range(100):
            j=a+k
            valid=j<len(r['time']) and r['legal'][j] and r['segment'][j]==r['segment'][a]
            assert bool(b['action_valid'][k])==valid
            if valid:
                restored=b['actions'][k].numpy()*np.asarray(stats['actions']['std'])+np.asarray(stats['actions']['mean'])+r['q'][a]
                assert np.max(np.abs(restored-r['u'][j]))<2e-6
                expected.append(dict(slot=k,timestamp=float(r['time'][j]),relative_command=(r['u'][j]-r['q'][a]).tolist()))
        # Independent raw time search, not causal_window or targets.
        rawq=[]
        for t in r['time'][a]+np.arange(-5,1)/10:
            ids=np.flatnonzero(r['time']<=t+1e-8);rawq.append(r['q'][ids[-1] if len(ids) else 0])
        restored=b['qpos'].numpy().reshape(6,29)*np.asarray(stats['qpos']['std'])+np.asarray(stats['qpos']['mean'])
        assert np.max(np.abs(restored-np.stack(rawq)))<2e-6
        force=[];valid=[]
        for t in r['time'][a]+np.arange(18)/30:
            ids=np.flatnonzero(r['force_time']<=t+1e-8);i=ids[-1] if len(ids) else 0
            obs=np.flatnonzero(r['time']<=t+1e-8);j=obs[-1] if len(obs) else -1
            legal=len(ids)>0 and r['force_valid'][i] and t-r['force_time'][i]<=1/120+2e-7 and t<=r['time'][-1]+1e-8 and j>=a and r['legal'][j] and r['segment'][j]==r['segment'][a]
            valid.append(bool(legal));force.append(r['force'][i])
        assert np.array_equal(valid,b['future_valid'].numpy())
        force=np.asarray(force);physical=np.concatenate((force,force-force[:1]),axis=-1)
        restored=b['future_tactile'].numpy()*np.asarray(stats['future_tactile']['std'])+np.asarray(stats['future_tactile']['mean'])
        assert np.max(np.abs(restored[np.asarray(valid)]-physical[np.asarray(valid)]))<2e-5
        rows.append(dict(category=label,identity=identity,anchor=a,time_s=float(r['time'][a]),action_valid=b['action_valid'].tolist(),future_valid=valid,first_legal_slot=expected[0],last_legal_slot=expected[-1]))
    atomic_json(root/'raw_timestamp_acceptance.json',dict(passed=True,rows=rows,fingers=['index','middle','ring','thumb','pinky'],numeric_permutation=False,normalization_once=True))


def aggregation_audit(root):
    from third_party.vitacformer.aggregation import make_aggregator
    from .vitac_controller import NativeLane
    from unittest.mock import patch
    from .vitac_training import corpus
    from .vitac_evaluation import read_json
    records,stats=corpus(root);r=next(iter(records.values()));limits=torch.tensor(r['joint_limits'],dtype=torch.float32)
    adapter=read_json('configs/vitacformer_evaluation.json')['baseline']['execution_adapter']
    class Ramp:
        def __init__(self):self.start=0
        def __call__(self,*args,**kw):
            self.block=np.repeat((self.start+np.arange(100))[:,None]*.001,29,axis=1).astype(np.float32)
            normalized=(self.block-np.asarray(stats['actions']['mean'],np.float32))/np.asarray(stats['actions']['std'],np.float32)
            return torch.from_numpy(normalized)[None],None,(None,None),None
    model=Ramp();lane=NativeLane(model,stats,limits,adapter,'cpu');reference=make_aggregator();errors=[];ramps=[]
    for tick in range(121):
        model.start=tick
        packet=dict(step_id=torch.tensor([tick]),episode_id=torch.tensor([0]),time_s=torch.tensor([tick/60.]),contact_time_s=torch.tensor([[(tick*2-1)/120,tick*2/120]]),
            contact_substeps_local_N=torch.zeros(1,2,5,3),contact_valid=torch.tensor([True]),image=torch.zeros(1,3,3,252,448,dtype=torch.uint8),camera_valid=torch.ones(1,3,dtype=torch.bool),
            camera_time_s=torch.ones(1,3)*tick/60,actuator_target_rad=torch.zeros(1,29))
        with patch('torch.cuda.synchronize',lambda:None):lane.observe(packet,dict(joint_position_rad=torch.zeros(1,29)),0)
        if tick%6==0:expected=np.asarray(reference.action_aggregate({'action':torch.from_numpy(model.block)[None]})['action'])
        errors.append(float(np.abs(lane.nominal.numpy()[0]-expected[tick%6]).max()));ramps.append(float(lane.nominal[0,0]))
    assert max(errors)<2e-6,errors
    assert abs(ramps[0]-.0465607)<1e-7
    lane.reset();assert lane.aggregator.agg_cfg['action']['action_list']==[]
    # Real saved absolute prediction blocks and actual submitted targets from previous dev.
    paths=sorted(Path('outputs/visuotactile/run/vitacformer_migration_20261129_01/development').glob('family*/V_*/plans.npz'))
    real=[]
    for path in paths:
        plans=np.load(path)['plans'];trace=np.load(path.with_name('trace.npz'));agg=make_aggregator();issued=[]
        for i,block in enumerate(plans):issued.extend(agg.action_aggregate({'action':torch.from_numpy(block)[None]})['action'])
        issued=np.asarray(issued,dtype=np.float32)[:len(trace['joint'])]
        np.savez_compressed(root/('author_real_blocks_'+path.parent.name+'.npz'),author_absolute=issued,old_nominal=trace['nominal'],old_command=trace['command'],old_actuator=trace['actuator_targets'],actual_q=trace['joint'])
        real.append(dict(path=str(path),blocks=len(plans),ticks=len(issued),old_vs_author_max=float(np.abs(issued-trace['nominal'][:len(issued)]).max()),note='Saved real blocks; changed nominal command is intentional. Native projection/execution parity checked in the four physical dev runs.'))
    assert real,'Real previous prediction blocks required'
    atomic_json(root/'aggregation_acceptance.json',dict(passed=True,ramp_tick0_rad=ramps[0],old_tick0_rad=0.,history_filled_tick=96,max_controller_vs_author_error=max(errors),reset_empty=True,real_saved_blocks=real,arm_raw='diagnostic only; executor consumes aggregated arm and hand after native projection'))


def comprehensive(root):
    root=Path(root)
    data_audit(root);input_parity(root);author_parity(root);gradients(root);aggregation_audit(root)
    atomic_json(root/'small_acceptance_complete.json',dict(passed=True,formal_updates=0))



def historical_lane():
    """Load the requested obsolete developer control only from fixed Git history."""
    import subprocess,types,hashlib
    source=subprocess.check_output(['git','show','c0a14672975e80b13b9a5fac09087c9dade2a0eb:visuotactile/vitac_controller.py'],text=True)
    module=types.ModuleType('visuotactile._historical_vitac_controller');module.__package__='visuotactile'
    exec(compile(source,'git:c0a1467:visuotactile/vitac_controller.py','exec'),module.__dict__)
    return module.NativeLane
