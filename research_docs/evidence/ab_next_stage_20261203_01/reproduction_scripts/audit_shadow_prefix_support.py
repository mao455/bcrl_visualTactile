"""CPU-only audit of already recorded teacher suggestions on training prefixes; no label admission."""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import importlib.util,json,time,gc
import h5py,numpy as np,torch
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.models.native_dp import load_residual
from visuotactile.anchor_continue import residual_prediction
from visuotactile.sensor_feedback import attach_records
from visuotactile.local_feedback_adapter import measured_gate,CENTER_PROFILE
from visuotactile.position_control import processed_expert_target,ExpertPositionBridge
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
class CPU:
 def block(self):return nullcontext()
torch.set_num_threads(2);assert not torch.cuda.is_initialized();began=time.time();rows=[];validation=[]
data_root=ROOT/'correction_round04_attempt01/learning_data_attempt02';registration=read(data_root/'registration.json')
ids=sorted(x['identity'] for x in registration['admission_receipts']);assert len(ids)==18
atomic_json(ROOT/'shadow_prefix_support_registration.json',dict(utc=began,identities=ids,selection='All18admitted R04 training histories, no development/test',formal_updates=0,new_physics=0,labels_added=0,source_sha256=sha256(__file__)))
spec=importlib.util.spec_from_file_location('native_recorded_suggestion',PROJECT/'isaacsimenvs/tasks/play/utils/action_utils.py');native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
proposals={}
data=read(data_root/'A/state_data/data.json')
for identity in ids:
 entry=data['entries'][identity];assert entry['split']=='train' and sha256(entry['path'])==entry['source_sha256'];path=Path(entry['path']).parent.parent/'numeric.h5'
 with h5py.File(path) as f:
  tr=f['episode/transition'];m=json.loads(f.attrs['metadata_json']);raw=torch.from_numpy(tr['expert_raw_policy_mean_before_clip'][:]);clipped=torch.from_numpy(tr['expert_shadow_command'][:]);previous=torch.from_numpy(f['episode/obs/actuator_target_rad'][:]);draw=torch.from_numpy(tr['expert_bridge_delay_rng_draw'][:]).long().reshape(-1)
  mapped=torch.from_numpy(tr['dagger/expert_mapped_target_rad'][:]);target=torch.from_numpy(tr['target_after_rad'][:]);valid=torch.from_numpy(tr['dagger/expert_label_valid'][:]).bool();source=torch.from_numpy(tr['dagger/control_source'][:]);delayed=torch.from_numpy(tr['dagger/expert_delayed_action'][:]);selected=torch.from_numpy(tr['dagger/expert_source_step'][:]).long().reshape(-1)
 assert m['expert_model_sha256']==read(ROOT/'session.json')['expert_sha256'];assert torch.equal(raw.clamp(-1,1),clipped)
 dr=m['config']['domain_randomization'];delay=bool(dr['use_action_delay'] and dr['action_delay_max']>0);index=draw if delay else torch.zeros_like(draw);expected_index=(torch.arange(len(raw))-index).clamp_min(0)
 assert torch.equal(delayed,clipped[expected_index]);assert torch.equal(selected,expected_index)
 canonical=m['joint_order'];lab=m['joint_order_lab'];perm=torch.tensor([canonical.index(j) for j in lab]);inverse=perm.argsort();limits=torch.tensor(m['joint_limits_rad']).reshape(29,2)
 proxy=SimpleNamespace(device='cpu',num_envs=len(raw),step_dt=m['control_dt'],cfg=SimpleNamespace(action=SimpleNamespace(**m['config']['action']),domain_randomization=SimpleNamespace(use_action_delay=False,action_delay_max=0)),_perm_canon_to_lab=perm,_prev_targets=previous[:,perm].clone(),_cur_targets=previous[:,perm].clone(),_arm_joint_ids=torch.arange(7),_hand_joint_ids=torch.arange(7,29),_arm_lower=limits[perm][:7,0],_arm_upper=limits[perm][:7,1],_hand_lower=limits[perm][7:,0],_hand_upper=limits[perm][7:,1])
 native.apply_action_pipeline(proxy,delayed);_,replayed=processed_expert_target(previous,proxy._cur_targets[:,inverse],ExpertPositionBridge.speed_scheme,m['control_dt']);error=float((replayed-mapped).abs().max());assert error<=2e-6;assert torch.equal(mapped[valid],target[valid]);assert not ((source==0)&valid).any()
 proposals[identity]=dict(mapped=mapped,previous=previous,prefix=source==0,valid=valid,actual=target)
 validation.append(dict(identity=identity,ticks=len(raw),prefix_ticks=int((source==0).sum()),legal_executed_ticks=int(valid.sum()),mapped_replay_max_abs_rad=error,legal_executed_targets_exact=True,raw_clipped_delay_and_source_indices_exact=True,source_sha256=entry['source_sha256'],numeric_sha256=sha256(path)))
for role in 'AB':
 root=ROOT/f'center_local_r04_{role}_e60_attempt01';assert read(root/'project_exit.json')['children_reaped'];rear=root/role/'backend'/role;cfg=read(rear/'configuration.json')['residual_pair'];data=read(rear/'state_data/data.json');index=read(rear/'nominal/index.json');records={}
 for identity in ids:
  p=rear/'nominal'/(identity+'.pt');assert sha256(p)==index['episodes'][identity]['sha256'];records[identity]=torch.load(p,map_location='cpu',weights_only=False)
 attach_records(records,data,cfg['sensor_geometry']);model=load_residual(torch.load(rear/'training/comparison_epoch_60.pt',map_location='cpu',weights_only=False),'cpu')
 for identity,record in records.items():
  prop=proposals[identity];assert torch.equal(prop['previous'],record['robot'][:,58:87]);assert torch.equal(prop['valid'],record['supervision_mask']);gate=measured_gate(record['sensor_geometry'],CENTER_PROFILE);prediction=residual_prediction(model,record,CPU())
  for region,mask in [('prefix_all',prop['prefix']),('prefix_positive_gate',prop['prefix']&(gate>0)),('legal_suffix_positive_gate',prop['valid']&(gate>0))]:
   n=int(mask.sum())
   if not n:continue
   err=(prediction-prop['mapped'])[mask];actual_err=(prop['actual']-prop['mapped'])[mask];pd=(prediction-prop['previous'])[mask];td=(prop['mapped']-prop['previous'])[mask]
   rows.append(dict(role=role,identity=identity,region=region,ticks=n,arm_mse_rad2=float(err[:,:7].square().mean()),hand_mse_rad2=float(err[:,7:].square().mean()),actual_command_arm_mse_rad2=float(actual_err[:,:7].square().mean()),actual_command_hand_mse_rad2=float(actual_err[:,7:].square().mean()),arm_delta_cos=float(torch.nn.functional.cosine_similarity(pd[:,:7],td[:,:7],dim=-1).mean()),hand_delta_cos=float(torch.nn.functional.cosine_similarity(pd[:,7:],td[:,7:],dim=-1).mean())))
 del model,records;gc.collect()
summary=[]
for role in 'AB':
 for region in ['prefix_all','prefix_positive_gate','legal_suffix_positive_gate']:
  selected=[r for r in rows if (r['role'],r['region'])==(role,region)];n=sum(r['ticks'] for r in selected)
  if n:summary.append(dict(role=role,region=region,ticks=n,**{k:sum(x[k]*x['ticks'] for x in selected)/n for k in ['arm_mse_rad2','hand_mse_rad2','actual_command_arm_mse_rad2','actual_command_hand_mse_rad2','arm_delta_cos','hand_delta_cos']}))
assert not torch.cuda.is_initialized()
result=dict(complete=True,utc=time.time(),wall_s=time.time()-began,validation=validation,rows=rows,summary=summary,formal_updates=0,new_physics=0,labels_added=0,final_test_opened=False,scope='Recorded teacher suggestions on actually visited training prefixes. Exact recorded raw/clipped/delay chain and native mapping reproduced; full recurrent teacher replay previously validated on first2admitted sources perrole only. Suggestions on source0 were NOT executed and have no demonstrated rescue outcome from those exact states. They remain diagnostics, not actual expert actions or admitted labels; no changes to original masks/data/weights. Candidate predictions are conditional replay on same records, not new autonomous performance.')
atomic_json(ROOT/'shadow_prefix_support_v1.json',result);print(json.dumps(summary))
