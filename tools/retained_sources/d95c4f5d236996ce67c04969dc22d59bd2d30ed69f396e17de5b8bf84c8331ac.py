"""Describe the extra center-gated region using only stored estimated poses."""
import json,time
import numpy as np,torch
from tools.ab_next_stage import ROOT,read
from visuotactile.local_feedback_adapter import measured_gate
from visuotactile.training_resources import atomic_json

def stat(x):return dict(n=len(x),p50=float(np.quantile(x,.5)),p95=float(np.quantile(x,.95)),maximum=float(np.max(x))) if len(x) else dict(n=0)
def angle(a,b):
 v=np.abs((a*b).sum(-1)/(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)))
 return np.degrees(2*np.arccos(np.clip(v,-1,1)))
def center(c):
 d=c[...,38:50].reshape(-1,4,3).mean(1).norm(dim=-1);reliable=(c[...,50]<.5)&(c[...,51]<=4/60.+1e-7)
 return torch.where(reliable,((.08-d)/.02).clamp(0.,1.),0.),d

def main():
 torch.set_num_threads(2);cache=ROOT/'sensor_geometry_reinitialize_r04_v1';entries={x['identity']:x for x in read(cache/'complete.json')['episodes']};rear=ROOT/'local_feedback_r04_A_e60_attempt01/A/backend/A';data=read(rear/'state_data/data.json');new_ids={x['identity'] for x in read(ROOT/'correction_round04_attempt01/learning_data_attempt02/registration.json')['admission_receipts']};groups={};rows=[]
 for identity in data['splits']['train']+data['splits']['validation']:
  payload=torch.load(rear/'nominal'/(identity+'.pt'),map_location='cpu',weights_only=False)
  with np.load(entries[identity]['cache']) as z:c=torch.from_numpy(z['condition'].copy());poses=z['poses'].copy()
  old=measured_gate(c);new,d=center(c);valid=payload['supervision_mask'].numpy();extra=(valid&(old.numpy()==0)&(new.numpy()>0));group='validation6' if identity in data['splits']['validation'] else 'new18' if identity in new_ids else 'old92'
  v=groups.setdefault(group,dict(distance_mm=[],angle_deg=[]));v['distance_mm'].extend(d.numpy()[extra]*1000);v['angle_deg'].extend(angle(poses[:,0,3:],poses[:,2,3:])[extra])
  assert np.max(np.abs(d.numpy()-np.linalg.norm(poses[:,0,:3]-poses[:,2,:3],axis=1)))<1e-6
 for r in read(ROOT/'center_gate_candidate_audit_v1.json')['development_rows']:
  role=r['role'];variant=r['variant'];root=ROOT/(f'{variant}_eval_{role}_e60_attempt01' if variant=='local_feedback_r04' else f'{variant}_eval_{role}_attempt01');p=root/f"{role}_development_{r['seed']}";log=read(p/'native_inference_timing.json')['sensor_geometry']['rows'];c=torch.tensor([x['condition'] for x in log]);old=measured_gate(c);new,d=center(c);extra=(old.numpy()==0)&(new.numpy()>0);held=r['first_held_tick'];angles=angle(np.array([x['object_est'][3:] for x in log]),np.array([x['goal_est'][3:] for x in log]));before=np.arange(len(extra))<(held if held is not None else len(extra));reliable=(c[:,50]<.5)&(c[:,51]<=4/60.+1e-7)
  assert not (new[~reliable]!=0).any()
  rows.append(dict(variant=variant,role=role,seed=r['seed'],success=r['success'],extra_ticks=int(extra.sum()),extra_before_retrospective_held=int((extra&before).sum()),extra_after_retrospective_held=int((extra&~before).sum()),first_extra_before_held=bool((extra&before).any()),extra_distance_mm=stat(d.numpy()[extra]*1000),extra_angle_deg=stat(angles[extra]),lost_or_stale_extra_ticks=0))
 summary=[]
 for variant in ['local_feedback_r04','rear_reinitialize_r04']:
  for role in 'AB':
   part=[r for r in rows if r['variant']==variant and r['role']==role];summary.append(dict(variant=variant,role=role,extra_ticks=sum(x['extra_ticks'] for x in part),extra_before_retrospective_held=sum(x['extra_before_retrospective_held'] for x in part),extra_after_retrospective_held=sum(x['extra_after_retrospective_held'] for x in part),before_held_seeds=[x['seed'] for x in part if x['extra_before_retrospective_held']]))
 assert not torch.cuda.is_initialized();result=dict(utc=time.time(),train_added_region={k:{name:stat(v) for name,v in values.items()} for k,values in groups.items()},development_summary=summary,development_rows=rows,formal_updates=0,new_physics=0,final_states_opened=False,scope='Angles and center distances from stored sensor estimates only; actual legal expert supervision retained. Held milestone used retrospectively for characterization only. Large coverage does not establish recoverability or preserve successful trajectories.')
 atomic_json(ROOT/'center_gate_region_audit_v1.json',result);print(json.dumps({k:result[k] for k in ['train_added_region','development_summary']}))
if __name__=='__main__':main()
