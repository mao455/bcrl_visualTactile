"""Staged immutable addition of verified executed full demonstrations to the current A/B pool."""
import copy,json,shutil,time
from pathlib import Path
import torch
from tools.ab_next_stage import read
from tools.tight_paired_pool import full_record
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.training_expansion import read_registry,validate_expansion_entry,validate_capture_binding
from visuotactile.narrow_data import aggregate_family_partitions,record,actual_configuration_labels
from visuotactile.checkpointing import save
from visuotactile.anchor_sampling import supervision_rows
from visuotactile.state_image_loss import geometry_loss_context

def build(source,out,role,entries,binding):
 source=Path(source).resolve();out=Path(out).resolve();assert not out.exists() and source!=out
 old=read(source/'data.json');registry=read_registry(binding,old)
 assert role in 'AB' and old['supervision']==('q_reached' if role=='A' else 'u_expert')
 assert len(old['splits']['train'])==110 and len(old['splits']['validation'])==6 and not old['splits']['test']
 assert len(old['normalization_train_ids'])==30 and set(old['normalization_train_ids'])<=set(old['splits']['train'])
 assert entries and not set(entries)&set(old['entries'])
 assert len({e['family'] for e in entries.values()})==len(entries)
 families=aggregate_family_partitions(old)
 for identity,entry in entries.items():
  validate_expansion_entry(entry,old,binding)
  assert entry['family'] not in families and entry['split']=='train'
  assert entry['trajectory_kind']=='full_expert_demonstration_v1' and entry['teacher_observation_source']=='repaired_rgbd_fk_actor140_v1'
  path=Path(entry['path']);receipt=read(path.parent.parent/'sensor_teacher_capture_audit.json');result=read(path.parent.parent/'result.json')
  assert receipt['passed'] and receipt['source_sha256']==sha256(path)==entry['source_sha256']
  assert result['software_complete'] and result['legal'] and result['success']
  _,metadata,_=record(path,episode=entry['episode'],privileged=False);validate_capture_binding(entry,metadata)
  families[entry['family']]='train'
 raw=torch.load(source/'numeric.pt',map_location='cpu',weights_only=False);assert raw['data_sha256']==sha256(source/'data.json')
 records={};contexts={};old_context=torch.load(source/'loss_context.pt',map_location='cpu',weights_only=False) if role=='A' else {}
 for identity in old['splits']['train']+old['splits']['validation']:
  original=raw['records'][identity]
  row={k:original[k] for k in ['robot','command','time','joint_limits']}
  row['q_reached']=original['q_reached'] if 'q_reached' in original else actual_configuration_labels(old['entries'][identity])[0]
  n=len(row['time']);row.update(u_expert=original.get('u_expert',row['command']),supervision_mask=original.get('supervision_mask',torch.ones(n,dtype=torch.bool)),control_segment=original.get('control_segment',torch.zeros(n,dtype=torch.long)))
  for key,value in row.items():
   if key in original:assert torch.equal(value,original[key]),(identity,key)
  supervision_rows(row);records[identity]=row
  if role=='A':contexts[identity]=old_context[identity] if identity in old_context else geometry_loss_context(old['entries'][identity])
 audits={}
 for identity,entry in entries.items():
  row,audits[identity]=full_record(entry,registry['families'][entry['family']]);supervision_rows(row);records[identity]=row
  if role=='A':contexts[identity]=geometry_loss_context(entry)
 splits=copy.deepcopy(old['splits']);splits['train']+=list(entries)
 registries=copy.deepcopy(old.get('training_expansion_registries',[]));assert binding not in registries;registries.append(binding)
 data=dict(copy.deepcopy(old),entries={**old['entries'],**entries},splits=splits,families=families,source_data_sha256=sha256(source/'data.json'),source_statistics_sha256=sha256(source/'statistics.pt'),normalization_scope='unchanged original30 training affine',training_expansion_registries=registries,aggregation=dict(version='sensor_teacher_full_aggregate_v1',selection='verified_successful_actual_sensor_conditioned_full_expert_execution',student_prefix_supervised=False,new_training_ids=list(entries),original_training_ids=list(old['splits']['train']),training_expansion_registry=binding))
 out.mkdir();shutil.copyfile(source/'statistics.pt',out/'statistics.pt');assert sha256(out/'statistics.pt')==sha256(source/'statistics.pt')
 atomic_json(out/'data.json',data);save(out/'numeric.pt',dict(contract=raw['contract'],data_sha256=sha256(out/'data.json'),records=records))
 if role=='A':save(out/'loss_context.pt',contexts)
 artifacts=['data.json','numeric.pt','statistics.pt']+(['loss_context.pt'] if role=='A' else [])
 atomic_json(out/'aggregation_complete.json',dict(complete=True,utc=time.time(),role=role,original110_retained=True,original6_validation_retained=True,original30_affines_exact=True,new_full_demonstrations=len(entries),new_actual_supervised_ticks=sum(len(records[i]['time']) for i in entries),all_legal_ticks=sum(int(records[i]['supervision_mask'].sum()) for i in splits['train']),actual_label_audits=audits,artifacts={n:sha256(out/n) for n in artifacts},final_test_opened=False,training_started=False))
 return data
