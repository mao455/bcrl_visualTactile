"""Consolidate closed autonomous configurations without pooling repeated families as independent tests."""
import csv,json,time
from pathlib import Path
from tools.ab_next_stage import ROOT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import write_csv
catalog=[('cadence_audit','old_weights_cadence'),('matched_audit_v2','matched_rear8'),
 ('h12_audit_v2','genuine_h12_front8_rear8'),('sensor_audit','rear_geometry8_vs_equal_updates'),
 ('correction_r01_audit_v2','correction_r01_front60_rear60'),('graph_audit_v2','same_r01_cuda_graph'),
 ('front_geometry_audit_v2','front_geometry_front60_rear60'),('dual_geometry_audit_v2','dual_geometry_rear60'),
 ('r02_audit_v2','correction_r02_front60_rear60'),('r03_frozen_new_audit_v2','frozen_r02_front_new92_rear1979'),
 ('r03_frozen_old_audit_v2','frozen_r02_front_old87_rear1979')]
if (ROOT/'local_feedback_audit_v1/summary.json').exists():catalog.append(('local_feedback_audit_v1','frozen_parent_local_feedback60'))
rows=[];paths=[]
for directory,label in catalog:
 p=ROOT/directory/'summary.json';d=read(p)
 for s in d['summaries']:
  role=s['role'];k=s.get('K',6 if role=='A' else 3);h=s.get('H',24)
  assert s['opportunities']==8
  rows.append(dict(experiment=label,role=role,variant=s.get('variant',''),H=h,K=k,ddim=16,
   planning_hz=60/k,feedback_hz=60,action_hz=60,physics_hz=120,
   opportunities=s['opportunities'],legal_complete=s['legal_complete'],confirmed_success=s['confirmed_success'],
   technical_unknown=s['technical_unknown'],illegal=s['illegal'],**s['stages'],
   summary_path=str(p),summary_sha256=sha256(p)))
 csv_path=ROOT/directory/'episodes.csv'
 if csv_path.exists():
  for r in csv.DictReader(csv_path.open()):
   if 'path' in r:paths.append(str(Path(r['path']).resolve()))
assert len(paths)==len(set(paths)), 'Duplicate physical opportunity among selected canonical audits'
result=dict(utc=time.time(),rows=rows,configuration_role_cells=len(rows),
 registered_opportunities=sum(r['opportunities'] for r in rows),
 legal_complete=sum(r['legal_complete'] for r in rows),technical_unknown=sum(r['technical_unknown'] for r in rows),
 illegal=sum(r['illegal'] for r in rows),development_families=read(ROOT/'registration.json')['seeds']['development'],
 unique_episode_paths_checked=len(paths),final_test_opened=False,
 scope='Each configuration/role has the same8 opened development families. Do not pool configurations into a population success rate or treat repeated-family opportunities as independent families.')
atomic_json(ROOT/'development_matrix.json',result);write_csv(ROOT/'development_matrix.csv',rows)
print(json.dumps({k:v for k,v in result.items() if k!='rows'}))
