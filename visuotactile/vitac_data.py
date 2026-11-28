"""Causal physical-time windows from the registered, real expert replay pool."""
from collections import OrderedDict
import json
from pathlib import Path
import cv2
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

CAMERAS = ('fixed_high', 'fixed_side', 'wrist_rgbd')
FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')
IMAGE_HW = (180, 320)


def read_json(path):
    return json.loads(Path(path).read_text())


def resize_rgb(rgb):
    """Recorded and live packets are RGB uint8, camera/channel/height/width."""
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8 or rgb.shape[:2] != (3, 3):
        raise ValueError('Three actual RGB uint8 cameras required')
    return np.stack([cv2.resize(x.transpose(1, 2, 0), IMAGE_HW[::-1],
                              interpolation=cv2.INTER_LINEAR).transpose(2, 0, 1) for x in rgb])


def image_tensor(rgb, *, augment=False):
    x = rgb.float().div(255.)
    if augment:
        from torchvision.transforms import functional as tf
        original_shape=x.shape
        x=x.flatten(0,1)
        # Applicable public augmentation; no Sharpa flips or wrist crops.
        x = tf.affine(x, float(torch.empty(()).uniform_(-.3,.3)), [0,0], .98, [0.,0.])
        x = tf.adjust_brightness(x, float(torch.empty(()).uniform_(1-20/255,1+20/255)))
        x = tf.adjust_contrast(x, float(torch.empty(()).uniform_(.8,1.2)))
        x = tf.adjust_saturation(x, float(torch.empty(()).uniform_(.8,1.2)))
        x=x.reshape(original_shape)
    mean=x.new_tensor([.485,.456,.406])[None,None,:,None,None]
    std=x.new_tensor([.229,.224,.225])[None,None,:,None,None]
    return (x-mean)/std


def force_window(times, forces, valid, grid):
    """Latest arrived 120Hz substep on a 30Hz grid, never nearest-future."""
    ix=np.searchsorted(times, np.asarray(grid)+1e-8, side='right')-1
    available=ix>=0; ix=ix.clip(0,len(times)-1)
    available &= valid[ix] & (times[ix] <= np.asarray(grid)+1e-8)
    available &= (np.asarray(grid)-times[ix] <= 1/120+2e-7)
    raw=np.where(available[:,None],forces[ix],0.).astype(np.float32)
    value=np.concatenate((raw,raw-raw[:1]),axis=-1)
    value[~available]=0.
    return value,available,ix


def causal_window(times, q, contact_times, forces, contact_valid, now):
    """One implementation shared by offline samples and the live controller."""
    qgrid=now+np.arange(-5,1,dtype=np.float64)/10
    qi=np.searchsorted(times,qgrid+1e-8,side='right')-1
    # Public closest-boundary history padding repeats only a past arrival.
    qhist=q[qi.clip(0,len(times)-1)].astype(np.float32)
    grid=now+np.arange(-17,1,dtype=np.float64)/30
    tactile,valid,fi=force_window(contact_times,forces,contact_valid,grid)
    return dict(qpos=qhist,tactile=tactile,history_force_valid=valid,
                proprio_grid=qgrid,tactile_grid=grid,proprio_index=qi,force_index=fi)


def targets(record, anchor):
    n=len(record['time']);idx=anchor+np.arange(100);safe=idx.clip(max=n-1)
    action_valid=(idx<n)&record['legal'][safe]&(record['segment'][safe]==record['segment'][anchor])
    actions=record['u'][safe]-record['q'][anchor]
    actions=np.where(action_valid[:,None],actions,0.).astype(np.float32)
    grid=record['time'][anchor]+np.arange(18,dtype=np.float64)/30
    tactile,force_valid,fi=force_window(record['force_time'],record['force'],record['force_valid'],grid)
    # Separate physical-time and expert-segment mask, independent of action slots.
    obs_ix=np.searchsorted(record['time'],grid+1e-8,side='right')-1
    safe_obs=obs_ix.clip(0,n-1)
    force_valid &= (grid<=record['time'][-1]+1e-8)&(obs_ix>=anchor)
    force_valid &= record['legal'][safe_obs]&(record['segment'][safe_obs]==record['segment'][anchor])
    tactile[~force_valid]=0.
    return dict(actions=actions,action_valid=action_valid,future_tactile=tactile,
                future_valid=force_valid,future_grid=grid)


def load_corpus(pool):
    pool=Path(pool);data=read_json(pool)
    if data['supervision']!='u_expert':raise ValueError('Registered B expert-command pool required')
    native=torch.load(pool.with_name('numeric.pt'),map_location='cpu',weights_only=False,mmap=True)['records']
    records={};joint_order=None;rows=[]
    for identity,entry in data['entries'].items():
        with h5py.File(entry['path'],'r') as f:
            g=f['episodes'][entry['episode']];meta=json.loads(f.attrs['metadata_json'])
            order=meta['joint_order'];joint_order=order if joint_order is None else joint_order
            if order!=joint_order or len(order)!=29:raise ValueError('Inconsistent real joint order')
            q=g['transition/diagnostics_before/joint_position_rad'][:].astype(np.float32)
            time=g['obs/time_s'][:];limits=np.asarray(meta['joint_limits_rad'],np.float32)[0]
            qobs=limits[:,0]+(g['obs/proprio'][:,:29]+1.)*.5*(limits[:,1]-limits[:,0])
            if not np.allclose(q,qobs,atol=2e-6,rtol=0):raise ValueError('Decoded observed q does not match pre-action real q')
            if 'dagger' in g['transition']:
                dg=g['transition/dagger'];legal=dg['expert_label_valid'][:].astype(bool)&(dg['control_source'][:]==1)
                u=dg['u_expert'][:].astype(np.float32);segment=dg['segment_id'][:]
            else:
                u=g['transition/target_after_rad'][:].astype(np.float32)
                legal=np.isfinite(u).all(-1)&g['transition/control_trace/valid'][:].astype(bool)
                segment=np.zeros(len(time),dtype=np.int64)
            previous=np.r_[False,legal[:-1]]
            starts=legal & (~previous | (segment!=np.r_[segment[0],segment[:-1]]))
            segment=np.where(legal,np.cumsum(starts),-1)
            reference=native[identity]
            if not np.array_equal(legal,reference['supervision_mask'].numpy().astype(bool)):
                raise ValueError('Raw authority mask differs from registered legal pool: '+identity)
            if not np.allclose(u[legal],reference['u_expert'].numpy()[legal],atol=1e-6,rtol=0):
                raise ValueError('Raw commands differ from registered expert targets: '+identity)
            raw=g['obs/contact_substeps_local_N'][:];ct=g['obs/contact_time_s'][:]
            cv=g['obs/contact_valid'][:].astype(bool)
            if raw.shape!=(len(time),2,5,3) or np.any(ct>time[:,None]+1e-7):
                raise ValueError('Future contact observation or incorrect local-force dimension')
            rec=dict(q=q,time=time,force_time=ct.reshape(-1),force=raw.reshape(-1,15),
                     force_valid=np.repeat(cv,2),legal=legal,segment=segment,u=u,entry=entry,
                     camera_time=g['obs/camera_time_s'][:],camera_valid=g['obs/camera_valid'][:],
                     camera_frame=g['obs/camera_frame'][:],joint_limits=np.asarray(meta['joint_limits_rad'])[0])
            if not np.all(np.isfinite(q)) or np.any(np.diff(time)<=0):raise ValueError('Invalid observation clock')
            records[identity]=rec
            rows.append(dict(identity=identity,split=entry['split'],family=entry['family'],
                             length=len(time),legal_anchors=int(legal.sum()),first_legal=int(np.flatnonzero(legal)[0]),
                             force_valid_ticks=int(cv.sum()),layout=entry.get('actual_layout','historical_registered_layout')))
    return records,dict(rows=rows,joint_order=joint_order,camera_order=CAMERAS,finger_order=FINGERS,
                        force_unit='N',force_frame='individual finger local frame',future_includes_current=True,
                        legal_mask='Raw expert_label_valid and authority, audited against registered B numeric.pt')


class Moments:
    def __init__(self,dim):self.n=0;self.s=np.zeros(dim);self.ss=np.zeros(dim)
    def add(self,x):
        x=np.asarray(x,dtype=np.float64).reshape(-1,len(self.s));self.n+=len(x);self.s+=x.sum(0);self.ss+=(x*x).sum(0)
    def result(self,floor=.01):
        mean=self.s/self.n;std=np.sqrt(np.maximum(self.ss/self.n-mean*mean,0.)).clip(min=floor)
        return dict(mean=mean.tolist(),std=std.tolist(),valid_samples=self.n)


def fit_statistics(records):
    moments={k:Moments(dim) for k,dim in [('qpos',29),('tactile',30),('future_tactile',30),('actions',29)]}
    for rec in records.values():
        if rec['entry']['split']!='train':continue
        for a in np.flatnonzero(rec['legal']):
            history=causal_window(rec['time'],rec['q'],rec['force_time'],rec['force'],rec['force_valid'],rec['time'][a])
            target=targets(rec,a);moments['qpos'].add(history['qpos'])
            moments['tactile'].add(history['tactile'][history['history_force_valid']])
            moments['future_tactile'].add(target['future_tactile'][target['future_valid']])
            moments['actions'].add(target['actions'][target['action_valid']])
    return {k:v.result() for k,v in moments.items()}


class PoolDataset(Dataset):
    def __init__(self,records,statistics,cache,split):
        self.records=records;self.statistics=statistics;self.cache=Path(cache);self.maps=OrderedDict()
        self.anchors=[(identity,int(a)) for identity,r in records.items() if r['entry']['split']==split for a in np.flatnonzero(r['legal'])]
    def __len__(self):return len(self.anchors)
    def normalize(self,key,value):
        s=self.statistics[key];return ((value-np.asarray(s['mean'],np.float32))/np.asarray(s['std'],np.float32)).astype(np.float32)
    def __getitem__(self,index):
        identity,a=self.anchors[index];r=self.records[identity]
        hist=causal_window(r['time'],r['q'],r['force_time'],r['force'],r['force_valid'],r['time'][a]);target=targets(r,a)
        if identity not in self.maps:self.maps[identity]=np.load(self.cache/(identity+'.npy'),mmap_mode='r')
        self.maps.move_to_end(identity)
        if len(self.maps)>12:self.maps.popitem(last=False)
        out=dict(qpos=self.normalize('qpos',hist['qpos']).reshape(-1),tactile=self.normalize('tactile',hist['tactile']).reshape(-1),
                 image=np.array(self.maps[identity][a],copy=True),actions=self.normalize('actions',target['actions']),
                 future_tactile=self.normalize('future_tactile',target['future_tactile']),
                 action_valid=target['action_valid'],future_valid=target['future_valid'],q_t=r['q'][a].copy())
        out['actions'][~target['action_valid']]=0.;out['future_tactile'][~target['future_valid']]=0.
        return {k:torch.from_numpy(v) for k,v in out.items()}


def cache_images(records,cache):
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True);result=[]
    for identity,r in records.items():
        out=cache/(identity+'.npy');tmp=out.with_suffix('.partial.npy')
        if out.exists():
            array=np.load(out,mmap_mode='r');assert array.shape==(len(r['time']),3,3,*IMAGE_HW);continue
        array=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.uint8,shape=(len(r['time']),3,3,*IMAGE_HW))
        with h5py.File(r['entry']['path']) as f:
            rgb=f['episodes'][r['entry']['episode']]['frames/rgb_u8']
            for a in range(len(r['time'])):
                # Each camera's latest valid image must already have arrived.
                indexes=[]
                for cam in range(3):
                    eligible=np.flatnonzero(r['camera_valid'][:a+1,cam] & (r['camera_time'][:a+1,cam]<=r['time'][a]+1e-8))
                    if not len(eligible):raise ValueError('No real arrived RGB: '+identity)
                    indexes.append(int(eligible[-1]))
                raw=rgb[a] if indexes==[a,a,a] else np.stack([rgb[indexes[c],c] for c in range(3)])
                array[a]=resize_rgb(raw)
        array.flush();del array;tmp.replace(out);result.append(str(out))
    return result
