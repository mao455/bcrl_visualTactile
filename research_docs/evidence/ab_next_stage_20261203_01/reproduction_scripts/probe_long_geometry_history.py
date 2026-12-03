"""CPU linear readout of recorded teacher increments; no deployed policy changes."""
import json,time
import numpy as np,torch
from tools.ab_next_stage import ROOT,read
from visuotactile.native_data import residual_batch
from visuotactile.models.native_dp import load_residual
from visuotactile.sensor_feedback import attach_records
from visuotactile.local_feedback_adapter import measured_gate,CENTER_PROFILE
from visuotactile.training_resources import atomic_json
from visuotactile.compact import sha256

@torch.no_grad()
def main():
 torch.set_num_threads(2);start=time.time();rows=[];bindings=[]
 for role in 'AB':
  root=ROOT/f'reinitialized_local_r04_{role}_e60_attempt03';reg=read(root/'registration.json');rear=root/role/'backend'/role;data=read(rear/'state_data/data.json');cfg=read(rear/'configuration.json')['residual_pair']
  records={i:torch.load(rear/'nominal'/(i+'.pt'),map_location='cpu',weights_only=False) for i in data['splits']['train']+data['splits']['validation']};attach_records(records,data,cfg['sensor_geometry'])
  model=load_residual(torch.load(reg['parent_backend'],map_location='cpu',weights_only=False),'cpu').eval().requires_grad_(False)
  with np.load(cfg['sensor_geometry']['normalization']) as z:gm=torch.tensor(z['mean']);gs=torch.tensor(z['std'])
  pop={}
  for identity,record in records.items():
   state=None;raws=[];n=len(record['robot'])
   for first in range(0,n,32):
    inputs=residual_batch([record],first,min(n,first+32),'cpu');inputs.pop('sensor_geometry');raw,state=model(inputs,state);raws.append(raw[0])
   parentraw=torch.cat(raws);g=((record['sensor_geometry']-gm)/gs).clamp(-10,10);robot=(record['robot']-model.robot_mean)/model.robot_std
   current=torch.cat([g,robot[:,:87],record['base'],parentraw],-1);assert current.shape==(n,197)
   history={}
   for mode,lags in [('short356',[1,6,12]),('long356',[16,64,128])]:
    pieces=[]
    for lag in lags:
     valid=torch.arange(n)>=lag;past=torch.zeros_like(g);past[lag:]=g[:-lag];pieces.extend([past,valid[:,None].float()])
    history[mode]=torch.cat(pieces,-1);mask=record['supervision_mask'].bool()&(measured_gate(record['sensor_geometry'],CENTER_PROFILE)>0)
   from visuotactile.execution_learning import ideal_execution_bounds
   previous=record['robot'][:,58:87];bounds=ideal_execution_bounds(previous,record['limits'],model.execution_adapter);span=(bounds[...,1]-bounds[...,0]).clamp_min(1e-6)
   y=(record['target']-previous)/span
   pop[identity]=dict(current=current[mask].double(),history={key:value[mask].double() for key,value in history.items()},y=y[mask].double(),span=span[mask].double())
  train=data['splits']['train'];validation=data['splits']['validation']
  for mode in ['current197','short356','long356']:
   features={i:(p['current'] if mode=='current197' else torch.cat([p['current'],p['history'][mode]],-1)) for i,p in pop.items()}
   x=torch.cat([features[i] for i in train]);y=torch.cat([pop[i]['y'] for i in train]);mu=x.mean(0);sd=x.std(0).clamp_min(1e-5)
   x=(x-mu)/sd;x=torch.cat([x,torch.ones(len(x),1)],-1);penalty=torch.eye(x.shape[1],dtype=x.dtype)*1e-3;penalty[-1,-1]=0
   coefficient=torch.linalg.solve(x.T@x/len(x)+penalty,x.T@y/len(x))
   for split,ids in [('train110',train),('validation6',validation)]:
    for i in ids:
     xx=(features[i]-mu)/sd;xx=torch.cat([xx,torch.ones(len(xx),1)],-1);pred=xx@coefficient;target=pop[i]['y'];error=pred-target;rad=error*pop[i]['span']
     if len(xx):rows.append(dict(role=role,mode=mode,split=split,identity=i,n=len(xx),arm_mse_span2=float(error[:,:7].square().mean()),hand_mse_span2=float(error[:,7:].square().mean()),arm_mse_rad2=float(rad[:,:7].square().mean()),hand_mse_rad2=float(rad[:,7:].square().mean())))
  bindings.append(dict(role=role,data_sha256=sha256(rear/'state_data/data.json'),parent_sha256=sha256(reg['parent_backend']),training_eligible_ticks=sum(len(pop[i]['y']) for i in train),validation_eligible_ticks=sum(len(pop[i]['y']) for i in validation)))
 summary=[]
 for role in 'AB':
  for mode in ['current197','short356','long356']:
   for split in ['train110','validation6']:
    selected=[r for r in rows if (r['role'],r['mode'],r['split'])==(role,mode,split)];n=sum(r['n'] for r in selected)
    summary.append(dict(role=role,mode=mode,split=split,n=n,**{k:sum(r[k]*r['n'] for r in selected)/n for k in ['arm_mse_span2','hand_mse_span2','arm_mse_rad2','hand_mse_rad2']}))
 assert not torch.cuda.is_initialized()
 atomic_json(ROOT/'geometry_long_history_probe_v1.json',dict(complete=True,utc=time.time(),wall_s=time.time()-start,rows=rows,summary=summary,bindings=bindings,diagnostic_linear_fits=6,policy_optimizer_updates=0,new_physics=0,labels_added=0,final_test_opened=False,scope='Fixed ridge1e-3, train-only feature normalization and110/6split, legal center-gate-positive targets only. Current197 matches adapter inputs; equal-dimensional shortlag1/6/12 versus longlag16/64/128 geometry and existence flags are causal recorded observations, fixed before outputs. Predict normalized actual expert target increments; no actuator projection or model deployment. Different readout dimensionality; held-out family fit is diagnostic, not autonomous benefit or proof of a causal bottleneck. No hyperparameter selection.'))
 print(json.dumps(summary))
if __name__=='__main__':main()
