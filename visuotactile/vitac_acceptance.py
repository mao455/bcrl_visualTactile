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


def input_parity(root):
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
        probe=InputProbe();live=NativeLane(probe,stats,torch.tensor(r['joint_limits'],dtype=torch.float32),baseline['execution_adapter'],'cpu')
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
    atomic_json(root/'live_offline_input_parity.json',dict(passed=True,rows=rows,
        scope='Actual raw source RGB, pre-action q, 120Hz local force and timestamps replayed through NativeLane.observe and compared with actual PoolDataset; CPU input probe only; no policy weights or simulator state changed'))
    return rows
