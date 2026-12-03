"""Measure actual geometry clipping and train support without changing any policy."""
import json,time
from pathlib import Path
import numpy as np,torch
from tools.ab_next_stage import ROOT,read
from visuotactile.local_feedback_adapter import measured_gate
from visuotactile.training_resources import atomic_json
from visuotactile.compact import sha256

def stats(v):
 return dict(n=len(v),p50=float(np.quantile(v,.5)),p95=float(np.quantile(v,.95)),maximum=float(np.max(v))) if len(v) else dict(n=0)
def main():
 torch.set_num_threads(2);rows=[];training=[];begin=time.time()
 normal=ROOT/'sensor_geometry_reinitialize_r04_v1/normalization.npz'
 with np.load(normal) as z:mean=z['mean'];std=z['std']
 train=ROOT/'local_feedback_r04_A_e60_attempt01/A/backend/A';data=read(train/'state_data/data.json')
 geometry={r['identity']:r for r in read(ROOT/'sensor_geometry_reinitialize_r04_v1/complete.json')['episodes']}
 for identity in data['splits']['train']:
  r=torch.load(train/'nominal'/(identity+'.pt'),map_location='cpu',weights_only=False)
  with np.load(geometry[identity]['cache']) as z:condition=z['condition'].copy()
  gate=measured_gate(torch.from_numpy(condition)).numpy();mask=r['supervision_mask'].numpy().astype(bool)&(gate>0)
  training.append(((condition-mean)/std)[mask])
 population=np.concatenate(training);lo=population.min(0);hi=population.max(0)
 for variant in ['local_feedback_r04','rear_reinitialize_r04']:
  for role in 'AB':
   pattern=f'{variant}_eval_{role}_'+('e60_' if variant=='local_feedback_r04' else '')+'attempt*'
   roots=[p for p in ROOT.glob(pattern) if (p/'project_complete.json').exists()];assert len(roots)==1
   root=roots[0];assert read(root/'project_exit.json')['children_reaped']
   for case in read(root/'plan.json')['cases']:
    p=root/case['name'];result=read(p/'result.json')
    if not result['legal'] or not result['software_complete']:continue
    log=read(p/'native_inference_timing.json')['sensor_geometry']['rows'];condition=np.array([x['condition'] for x in log],np.float32);gate=measured_gate(torch.from_numpy(condition)).numpy();raw=(condition-mean)/std
    for region,mask in [('all',np.ones(len(gate),bool)),('gate_positive',gate>0)]:
     v=raw[mask];clipped=np.abs(v)>10
     rows.append(dict(variant=variant,role=role,seed=case['spec']['seed'],success=result['success'],region=region,ticks=len(v),maximum_absolute_feature=stats(np.abs(v).max(1)),clipped_ticks=int(clipped.any(1).sum()),clipped_features=clipped.sum(0).tolist(),outside_train_ticks=int(((v<lo)|(v>hi)).any(1).sum())))
 summary=[]
 for variant in ['local_feedback_r04','rear_reinitialize_r04']:
  for role in 'AB':
   part=[r for r in rows if r['variant']==variant and r['role']==role and r['region']=='gate_positive'];n=sum(r['ticks'] for r in part)
   summary.append(dict(variant=variant,role=role,gate_positive_ticks=n,clipped_ticks=sum(r['clipped_ticks'] for r in part),clipped_features=np.array([r['clipped_features'] for r in part]).sum(0).tolist(),outside_train_ticks=sum(r['outside_train_ticks'] for r in part)))
 assert not torch.cuda.is_initialized()
 result=dict(utc=time.time(),wall_s=time.time()-begin,normalization_sha256=sha256(normal),train_gate_positive_ticks=len(population),train_clipped_ticks=int((np.abs(population)>10).any(1).sum()),train_feature_maximum=np.abs(population).max(0).tolist(),mean=mean.tolist(),std=std.tolist(),summary=summary,rows=rows,new_physics=0,formal_updates=0,final_test_opened=False,scope='Actual supplied geometry after original ActorBridge observation clip, before additional model normalization clip10. Train support uses110 legal repaired gate-positive histories; developed policies used their explicit original or reacquiring estimate. Descriptive support only, not a causal benefit of changing normalization.')
 atomic_json(ROOT/'geometry_input_support_v1.json',result);print(json.dumps({k:v for k,v in result.items() if k in ['summary','train_gate_positive_ticks','train_clipped_ticks','wall_s']}))
if __name__=='__main__':main()
