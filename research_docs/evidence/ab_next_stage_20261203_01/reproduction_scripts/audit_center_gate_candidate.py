"""Read-only observed-center gate coverage, no policy mutation or performance claim."""
import json,time
from pathlib import Path
import torch,numpy as np
from tools.ab_next_stage import ROOT,read
from visuotactile.local_feedback_adapter import measured_gate
from visuotactile.vitac_report import episode_metrics
from visuotactile.training_resources import atomic_json

def center_gate(c):
 distance=c[...,38:50].reshape(-1,4,3).mean(1).norm(dim=-1)
 reliable=(c[...,50]<.5)&(c[...,51]<=4/60.+1e-7)
 return torch.where(reliable,((.08-distance)/.02).clamp(0.,1.),0.),distance

def main():
 torch.set_num_threads(2);started=time.time();train=[];rows=[]
 root=ROOT/'local_feedback_r04_A_e60_attempt01/A/backend/A';data=read(root/'state_data/data.json')
 geometry={r['identity']:r for r in read(ROOT/'sensor_geometry_reinitialize_r04_v1/complete.json')['episodes']}
 for identity in data['splits']['train']+data['splits']['validation']:
  payload=torch.load(root/'nominal'/(identity+'.pt'),map_location='cpu',weights_only=False)
  with np.load(geometry[identity]['cache']) as z:c=torch.from_numpy(z['condition'].copy())
  old=measured_gate(c);new,distance=center_gate(c);valid=payload['supervision_mask'].bool()
  assert not ((old>0)&(new==0)).any()
  train.append(dict(identity=identity,split='train' if identity in data['splits']['train'] else 'validation',legal_ticks=int(valid.sum()),old_eligible=int((valid&(old>0)).sum()),new_eligible=int((valid&(new>0)).sum()),new_only_labels=int((valid&(old==0)&(new>0)).sum())))
 for variant in ['local_feedback_r04','rear_reinitialize_r04']:
  for role in 'AB':
   pattern=f'{variant}_eval_{role}_'+('e60_' if variant=='local_feedback_r04' else '')+'attempt*'
   roots=[p for p in ROOT.glob(pattern) if (p/'project_complete.json').exists()];assert len(roots)==1
   root=roots[0];assert read(root/'project_exit.json')['children_reaped']
   for case in read(root/'plan.json')['cases']:
    p=root/case['name'];result=read(p/'result.json')
    if not result['software_complete'] or not result['legal']:continue
    records=read(p/'native_inference_timing.json')['sensor_geometry']['rows'];c=torch.tensor([r['condition'] for r in records]);old=measured_gate(c);new,distance=center_gate(c)
    metric=episode_metrics(p);held=metric['first_held_tick'];first=int((new>0).nonzero()[0]) if (new>0).any() else None
    direct=np.linalg.norm(np.asarray([x['object_est'][:3] for x in records])-np.asarray([x['goal_est'][:3] for x in records]),axis=1)
    max_error=float(np.abs(distance.numpy()-direct).max());assert max_error<1e-6
    rows.append(dict(variant=variant,role=role,seed=case['spec']['seed'],success=result['success'],**metric,
      old_gate_positive_ticks=int((old>0).sum()),new_gate_positive_ticks=int((new>0).sum()),new_only_ticks=int(((old==0)&(new>0)).sum()),first_new_gate=first,
      any_new_gate_before_retrospective_held=bool(first is not None and (held is None or first<held)),center_reconstruction_max_error_m=max_error))
 summary=[]
 for variant in ['local_feedback_r04','rear_reinitialize_r04']:
  for role in 'AB':
   v=[r for r in rows if r['variant']==variant and r['role']==role]
   summary.append(dict(variant=variant,role=role,episodes=len(v),old_gate_positive_ticks=sum(x['old_gate_positive_ticks'] for x in v),new_gate_positive_ticks=sum(x['new_gate_positive_ticks'] for x in v),new_only_ticks=sum(x['new_only_ticks'] for x in v),newly_opened_episodes=[x['seed'] for x in v if not x['old_gate_positive_ticks'] and x['new_gate_positive_ticks']],opened_before_retrospective_held=[x['seed'] for x in v if x['any_new_gate_before_retrospective_held']]))
 population={split:{key:sum(r[key] for r in train if r['split']==split) for key in ['legal_ticks','old_eligible','new_eligible','new_only_labels']} for split in ['train','validation']}
 assert not torch.cuda.is_initialized()
 atomic_json(ROOT/'center_gate_candidate_audit_v1.json',dict(utc=time.time(),wall_s=time.time()-started,training=population,train_rows=train,development_rows=rows,development_summary=summary,formal_updates=0,new_physics=0,final_test_opened=False,scope='Counterfactual gate coverage only on already recorded observations. Mean of symmetric four observed keypoint errors equals observed object-center displacement, independently checked against sensor pose logs. Reliability unchanged; thresholds60/80mm unchanged; no native truth used in proposed gate. Retrospective held milestone is diagnostic, not runtime gate or causal safety/success guarantee.'))
 print(json.dumps(dict(training=population,development_summary=summary)))
if __name__=='__main__':main()
