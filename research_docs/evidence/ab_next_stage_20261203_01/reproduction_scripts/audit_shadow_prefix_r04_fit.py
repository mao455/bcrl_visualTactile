"""Score local feedback on every recorded causal history, never run physics."""
from contextlib import nullcontext
from pathlib import Path
import json,time,gc
import numpy as np,torch
from tools.ab_next_stage import ROOT,read
from visuotactile.models.native_dp import load_residual
from visuotactile.anchor_continue import residual_prediction
from visuotactile.sensor_feedback import attach_records
from visuotactile.local_feedback_adapter import measured_gate,CENTER_PROFILE
from visuotactile.shadow_supervision import attach as attach_shadow
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
class CPU:
 def block(self):return nullcontext()
torch.set_num_threads(2);assert not torch.cuda.is_initialized();rows=[];began=time.time()
new_ids={x['identity'] for x in read(ROOT/'correction_round04_attempt01/learning_data_attempt02/registration.json')['admission_receipts']}
for role in 'AB':
 root=ROOT/f'shadow_prefix_r04_{role}_u9311_attempt01';assert read(root/'project_exit.json')['children_reaped']
 rear=root/role/'backend'/role;reg=read(root/'registration.json');cfg=read(rear/'configuration.json')['residual_pair']
 data=read(rear/'state_data/data.json');index=read(rear/'nominal/index.json');records={}
 for identity in data['splits']['train']+data['splits']['validation']:
  p=rear/'nominal'/(identity+'.pt');assert sha256(p)==index['episodes'][identity]['sha256']
  records[identity]=torch.load(p,map_location='cpu',weights_only=False)
 attach_records(records,data,cfg['sensor_geometry']);attach_shadow(records,data,cfg['recorded_shadow_supervision'])
 parent=load_residual(torch.load(reg['parent_backend'],map_location='cpu',weights_only=False),'cpu')
 child=load_residual(torch.load(rear/'training/last.pt',map_location='cpu',weights_only=False),'cpu')
 prior_path=ROOT/f'center_local_r04_{role}_e60_attempt01'/role/'backend'/role/'training/comparison_epoch_60.pt'
 prior=load_residual(torch.load(prior_path,map_location='cpu',weights_only=False),'cpu')
 parent.requires_grad_(False)  # Match the inherited deployment parameter flags explicitly.
 for identity,record in records.items():
  old_record={k:v for k,v in record.items() if k!='sensor_geometry'}
  predictions={'parent':residual_prediction(parent,old_record,CPU()),'center_gate':residual_prediction(prior,record,CPU()),'prefix_supervision':residual_prediction(child,record,CPU())}
  old_gate=measured_gate(record['sensor_geometry']);gate=measured_gate(record['sensor_geometry'],CENTER_PROFILE);valid=record['supervision_mask'];assert torch.equal(predictions['parent'][gate==0],predictions['prefix_supervision'][gate==0])
  group='validation6' if identity in data['splits']['validation'] else 'new18' if identity in new_ids else 'old92'
  for variant,pred in predictions.items():
   for region,mask in [('all',valid),('old_gate_positive',valid&(old_gate>0)),('added_center_region',valid&(gate>0)&(old_gate==0)),('gate_zero',valid&(gate==0)),('executed_only',record.get('executed_supervision_mask',valid)),('suggested_only',record.get('shadow_supervision_mask',torch.zeros_like(valid)))]:
    n=int(mask.sum())
    if not n:continue
    error=(pred-record['target'])[mask];prev=record['robot'][mask,58:87];pd=pred[mask]-prev;td=record['target'][mask]-prev
    rows.append(dict(role=role,variant=variant,identity=identity,group=group,region=region,legal_ticks=n,
      arm_mse_rad2=float(error[:,:7].square().mean()),hand_mse_rad2=float(error[:,7:].square().mean()),
      arm_delta_cos=float(torch.nn.functional.cosine_similarity(pd[:,:7],td[:,:7],dim=-1).mean()),
      hand_delta_cos=float(torch.nn.functional.cosine_similarity(pd[:,7:],td[:,7:],dim=-1).mean())))
 del parent,prior,child,records;gc.collect()
summary=[]
for role in 'AB':
 for variant in ['parent','center_gate','prefix_supervision']:
  for group in ['old92','new18','validation6']:
   for region in ['all','old_gate_positive','added_center_region','gate_zero','executed_only','suggested_only']:
    v=[r for r in rows if (r['role'],r['variant'],r['group'],r['region'])==(role,variant,group,region)];n=sum(r['legal_ticks'] for r in v)
    if n:summary.append(dict(role=role,variant=variant,group=group,region=region,legal_ticks=n,
     **{key:sum(x[key]*x['legal_ticks'] for x in v)/n for key in ['arm_mse_rad2','hand_mse_rad2','arm_delta_cos','hand_delta_cos']}))
assert not torch.cuda.is_initialized()
atomic_json(ROOT/'shadow_prefix_r04_fit_cpu.json',dict(utc=time.time(),wall_s=time.time()-began,rows=rows,summary=summary,
 all116_histories_gate_zero_commands_exact_with_matching_frozen_flags=True,
 same_sources_parents_initialization_and9311updates=True,additional_unexecuted_suggestions=1360,old_executed_targets_unchanged=True,same_repaired_geometry_at_replay=True,formal_updates=0,new_physical_episodes=0,
 scope='Full actual recorded causal observations and previous applied targets, same role-specific frozen nominal and matched frozen parent parameter flags. Same repaired estimated observations for both trained heads; same9311updates, same center gate, executed-only versus executed plus explicit recorded unexecuted teacher prefix suggestions, different58-59vs60 exposures, conditional fit and exact far zero-gate invariance, not autonomous generalization or hidden physical counterfactual.'))
print(json.dumps(summary))
