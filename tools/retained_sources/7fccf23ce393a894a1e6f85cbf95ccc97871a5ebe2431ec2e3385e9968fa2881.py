"""Recorded train/development feature support; no new labels or native object truth input."""
import json,time
import h5py,numpy as np,torch
from tools.ab_next_stage import ROOT,read
from visuotactile.local_feedback_adapter import measured_gate
from visuotactile.training_resources import atomic_json

def stats(x):return dict(n=len(x),p50=float(np.quantile(x,.5)),p95=float(np.quantile(x,.95)),maximum=float(np.max(x))) if len(x) else dict(n=0)
def main():
 torch.set_num_threads(2);rows=[];bounds=[]
 for role in 'AB':
  train=ROOT/f'local_feedback_r04_{role}_e60_attempt01'/role/'backend'/role;data=read(train/'state_data/data.json');saved=torch.load(train/'training/comparison_epoch_60.pt',map_location='cpu',weights_only=False);mean=saved['model']['robot_mean'][:87].numpy();std=saved['model']['robot_std'][:87].numpy();values=[]
  geometry={r['identity']:r for r in read(ROOT/'sensor_geometry_cache_r04_v1/complete.json')['episodes']}
  for identity in data['splits']['train']:
   record=torch.load(train/'nominal'/(identity+'.pt'),map_location='cpu',weights_only=False)
   with np.load(geometry[identity]['cache']) as z:gate=measured_gate(torch.from_numpy(z['condition'].copy())).numpy()
   mask=record['supervision_mask'].numpy().astype(bool)&(gate>0);raw=(record['robot'][:,:87].numpy()-mean)/std
   values.append(raw[mask])
  population=np.concatenate(values);lower=population.min(0);upper=population.max(0);bounds.append(dict(role=role,legal_gate_positive_ticks=len(population),normalized_train_lower=lower.tolist(),normalized_train_upper=upper.tolist(),maximum_absolute_feature_per_tick=stats(np.abs(population).max(1)),fraction_ticks_any_feature_above10=float((np.abs(population).max(1)>10).mean())))
  roots=[p for p in ROOT.glob(f'local_feedback_r04_eval_{role}_e60_attempt*') if (p/'project_complete.json').exists()];assert len(roots)==1;root=roots[0]
  for case in read(root/'plan.json')['cases']:
   p=root/case['name'];result=read(p/'result.json')
   if not result['legal'] or not result['software_complete']:continue
   sensor=read(p/'native_inference_timing.json')['sensor_geometry']['rows'];conditions=torch.tensor([s['condition'] for s in sensor]);gate=measured_gate(conditions).numpy()
   with h5py.File(p/'numeric.h5') as f:
    tr=f['episode/transition/diagnostics_before'];q=tr['joint_position_rad'][:];qd=tr['joint_velocity_rad_s'][:];target=f['episode/obs/actuator_target_rad'][:len(q)]
   raw=(np.concatenate([q,qd,target],axis=1)-mean)/std;assert len(raw)==result['steps']==len(gate)
   for region,mask in [('all',np.ones(len(raw),bool)),('gate_positive',gate>0)]:
    v=raw[mask]
    rows.append(dict(role=role,seed=case['spec']['seed'],success=result['success'],cohort='old8' if case['spec']['seed']<291204000 else 'fresh8',region=region,ticks=len(v),maximum_absolute_feature_per_tick=stats(np.abs(v).max(1)),fraction_ticks_any_feature_above10=float((np.abs(v).max(1)>10).mean()) if len(v) else None,fraction_ticks_outside_training_extrema=float(((v<lower)|(v>upper)).any(1).mean()) if len(v) else None))
 assert not torch.cuda.is_initialized();atomic_json(ROOT/'local_feedback_r04_input_support.json',dict(utc=time.time(),rows=rows,train_bounds=bounds,new_physics=0,formal_updates=0,scope='First87 adapter robot features: canonical observed q/qd and current actuator target; reference extrema from110 training legal gate-positive ticks; observed-geometry gate only; support excursions are diagnostic, not evidence of a causal failure or a clipping benefit',final_test_opened=False))
 print(json.dumps(bounds))
if __name__=='__main__':main()
