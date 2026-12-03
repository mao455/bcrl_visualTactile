import importlib.util,json,time
from pathlib import Path
import torch
from tools.ab_next_stage import ROOT,read
from visuotactile.sensor_feedback import attach_records
from visuotactile.bounded_extension import rear_group_boundaries
from visuotactile.training_resources import atomic_json
stage=ROOT/'staging/shadow_supervision';s=importlib.util.spec_from_file_location('visuotactile.shadow_supervision',stage/'shadow_supervision.py');module=importlib.util.module_from_spec(s);s.loader.exec_module(module);torch.set_num_threads(2)
root=ROOT/'center_local_r04_A_e60_attempt01/A/backend/A';cfg=read(root/'configuration.json')['residual_pair'];data=read(root/'state_data/data.json');ids=data['splits']['train'];records={i:torch.load(root/'nominal'/(i+'.pt'),map_location='cpu',weights_only=False) for i in ids+data['splits']['validation']};attach_records(records,data,cfg['sensor_geometry']);before={i:records[i]['supervision_mask'].clone() for i in ids};module.attach(records,data,read(ROOT/'shadow_prefix_overlay_staged_v1/profile.json'));after={i:records[i]['supervision_mask'].clone() for i in ids};a=rear_group_boundaries(before,maximum_epochs=62,seed=cfg['initialization_seed']);b=rear_group_boundaries(after,maximum_epochs=60,seed=cfg['initialization_seed']);common=sorted(set(a)&set(b));last=max(x for x in common if x<=9311)
result=dict(utc=time.time(),original9311_boundary=a.get(9311),overlay9311_boundary=b.get(9311),largest_common_not_above9311=last,original_boundary_at_common=a[last],overlay_boundary_at_common=b[last],latest_common=common[-1],original_latest=a[common[-1]],overlay_latest=b[common[-1]],formal_updates=0,scope='Prospective complete-group stop check, not training approval or completed learning')
atomic_json(stage/'matched_boundary.json',result);print(json.dumps(result))
