"""Staged actual-suffix extension preserving the full118-pool and its labels."""
import copy,json,time
from pathlib import Path
import torch
from tools.ab_next_stage import read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.checkpointing import save
from visuotactile.narrow_data import build_dagger_aggregate

def build(source,out,role,entries,binding):
 source=Path(source).resolve();out=Path(out).resolve();assert not out.exists() and entries
 old=read(source/'data.json');assert len(old['splits']['train'])==118 and old['aggregation']['version']=='sensor_teacher_full_aggregate_v1'
 assert len(old['splits']['validation'])==6 and not old['splits']['test']
 for identity,e in entries.items():
  p=Path(e['path']).parent.parent;audit=read(p/'sensor_teacher_takeover_audit.json');r=read(p/'result.json')
  assert audit['passed'] and audit['accepted_for_training'] and audit['source_sha256']==sha256(e['path'])==e['source_sha256']
  assert r['software_complete'] and r['legal'] and r['dagger']['expert_takeover_success'] and e['teacher_observation_source']=='repaired_rgbd_fk_actor140_v1'
 data=build_dagger_aggregate(source,entries,out,'q_reached' if role=='A' else 'u_expert',include_geometry=role=='A',include_frontend_tactile=False,training_expansion_registry=binding)
 data['aggregation'].update(version='sensor_teacher_takeover_aggregate_v1',selection='verified_successful_executed_sensor_teacher_suffixes',original_training_ids=list(old['splits']['train']),source_manifest=dict(path=str(source/'data.json'),sha256=sha256(source/'data.json')))
 data['normalization_scope']='unchanged original30 training affine'
 raw=torch.load(out/'numeric.pt',map_location='cpu',weights_only=False);before=torch.load(source/'numeric.pt',map_location='cpu',weights_only=False)
 assert raw['data_sha256']==sha256(out/'data.json') and before['data_sha256']==sha256(source/'data.json')
 for identity in old['splits']['train']+old['splits']['validation']:
  assert data['entries'][identity]==old['entries'][identity]
  for key,value in before['records'][identity].items():assert torch.equal(value,raw['records'][identity][key]),(identity,key)
 atomic_json(out/'data.json',data);raw['data_sha256']=sha256(out/'data.json');save(out/'numeric.pt',raw)
 assert sha256(out/'statistics.pt')==sha256(source/'statistics.pt')
 atomic_json(out/'aggregation_complete.json',dict(complete=True,utc=time.time(),original118_retained=True,original_full8_retained=True,original6_validation_retained=True,old_numeric_every_tensor_exact=True,original30_affines_exact=True,new_corrections=len(entries),new_actual_suffix_ticks=sum(int(raw['records'][i]['supervision_mask'].sum()) for i in entries),all_legal_ticks=sum(int(raw['records'][i]['supervision_mask'].sum()) for i in data['splits']['train']),artifacts={n:sha256(out/n) for n in ['data.json','numeric.pt','statistics.pt']+(['loss_context.pt'] if role=='A' else [])},final_test_opened=False))
 return data
