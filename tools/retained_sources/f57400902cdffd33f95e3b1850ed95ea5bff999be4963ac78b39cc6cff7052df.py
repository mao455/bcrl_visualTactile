"""Consolidate completed configurations and cohorts; repeated seeds are not independent replications."""
import csv,json,time
from pathlib import Path
from tools.ab_next_stage import ROOT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import write_csv
base=read(ROOT/'development_matrix.json');rows=[dict(r,cohort='old8') for r in base['rows']]
for directory,label in [('fresh_local_development_20261204_01/audit_v1','fresh_original_and_local92'),('local_feedback_r04_audit_v1','local110'),('rear_reinitialize_r04_audit_v1','local110_runtime_reacquisition'),('reinitialized_local_r04_audit_v1','matched_reacquisition_local110')]:
 p=ROOT/directory/'summary.json'
 if not p.exists():continue
 summary=read(p)
 if summary.get('complete') is False:continue
 entries=summary.get('cohorts',summary.get('summaries'))
 assert entries is not None,(directory,summary.keys())
 for item in entries:
  role=item['role'];h=item.get('H',24 if role=='A' else 12);k=item.get('K',6 if role=='A' else 3);variant=item.get('variant','');cohort=item.get('cohort','fresh8')
  rows.append(dict(experiment=label,role=role,variant=variant,H=h,K=k,ddim=16,planning_hz=60/k,feedback_hz=60,action_hz=60,physics_hz=120,cohort=cohort,opportunities=item['opportunities'],legal_complete=item['legal_complete'],confirmed_success=item['confirmed_success'],technical_unknown=item['technical_unknown'],illegal=item['illegal'],**item['stages'],summary_path=str(p),summary_sha256=sha256(p)))
keys=[(r['experiment'],r['role'],r['variant'],r['H'],r['K'],r['cohort']) for r in rows];assert len(keys)==len(set(keys))
for r in rows:assert r['opportunities']==8 and r['opportunities']==r['legal_complete']+r['technical_unknown']+r['illegal']
result=dict(utc=time.time(),rows=rows,configuration_role_cohort_cells=len(rows),registered_opportunities=sum(r['opportunities'] for r in rows),legal_complete=sum(r['legal_complete'] for r in rows),technical_unknown=sum(r['technical_unknown'] for r in rows),illegal=sum(r['illegal'] for r in rows),cohorts=dict(old8=read(ROOT/'registration.json')['seeds']['development'],fresh8=list(range(291204000,291204008))),final_test_opened=False,scope='Each row is one already-opened8-family development cohort and complete policy configuration. Never pool rows into a generalization success rate. Scientific labels and paired confidence intervals remain in canonical row-linked audits.')
atomic_json(ROOT/'development_matrix_v2.json',result);write_csv(ROOT/'development_matrix_v2.csv',rows);print(json.dumps({k:v for k,v in result.items() if k!='rows'}))
