"""Summarize completed current-session development without pooling repeated families."""
import csv,json,time
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
sources=[('cadence_audit','原权重提频'),('matched_audit_v2','匹配K后端8轮'),('h12_audit_v2','真正H12前后端8轮'),('sensor_audit','后端几何8轮及等更新对照'),('correction_r01_audit_v2','R01纠偏78池完整60轮'),('front_geometry_audit_v2','前端几何78池60轮'),('dual_geometry_audit_v2','前后端几何78池60轮'),('graph_audit_v2','同权重CUDA图执行'),('r02_audit_v2','R02纠偏87池完整60轮'),('r03_frozen_new_audit_v2','R03新92池冻结前端1979更新'),('r03_frozen_old_audit_v2','旧87池等1979更新'),('local_feedback_audit_v1','92池局部反馈60轮'),('fresh_local_development_20261204_01/audit_v1','新增开发父本与92局部头'),('local_feedback_r04_audit_v1','R04新110池局部60轮'),('rear_reinitialize_r04_audit_v1','同R04权重仅估计重初始化'),('reinitialized_local_r04_audit_v1','匹配修复估计110池局部60轮'),('center_local_r04_audit_v1','中心距离门110池局部60轮'),('history_local_r04_audit_v1','因果短历史110池局部60轮'),('shadow_prefix_r04_audit_v1','显式建议监督等9311更新')]
sources.extend([('recurrent_local_r04_audit_v1','连续局部GRU110池60轮'),('fresh_development16_20261204_01/audit_v1','新增16开发父本与冻结局部候选'),('sensor_target_r04_audit_v1','未执行传感条件教师目标60轮')])
sources.append(('reliable_local_r04_audit_v1','仅传感质量门110池60轮'))
sources.append(('sensor_teacher01_local_audit_v1','实际传感教师118池中心门60轮'))
sources.append(('sensor_takeover01_local_audit_v1','实际传感教师纠偏125池中心门60轮'))
sources.append(('sensor_suffix_weight01_local_audit_v1','同125池实际新后缀4倍loss60轮'))
sources.append(('frozen_feature_training01_local_audit_v1','同125池冻结输入缓存等更新60轮'))
sources.append(('frontend_adapt12501_local_audit_v1','同125池前端8遍与匹配局部60遍'))
rows=[];pending=[]
for folder,label in sources:
 path=ROOT/folder/'summary.json'
 if not path.exists():pending.append(dict(label=label,source=str(path)));continue
 d=read(path)
 if d.get('complete') is False:pending.append(dict(label=label,source=str(path)));continue
 # A source either reports16opportunities or two disjoint8cohorts, never both.
 values=d.get('cohorts') or d['summaries']
 for value in values:
  role=value['role'];base=next((s for s in d['summaries'] if s['role']==role),value)
  h=value.get('H',base.get('H',24));k=value.get('K',base.get('K',6 if role=='A' else 3))
  cohort=value.get('cohort','fresh16' if folder.startswith('fresh_development16') else 'fresh8' if folder.startswith('fresh_local') else 'old8');n=value.get('opportunities',8)
  assert value['legal_complete']+value['illegal']+value['technical_unknown']==n
  rows.append(dict(experiment=label,variant=value.get('variant',''),role=role,cohort=cohort,H=h,K=k,planning_hz=60/k,opportunities=n,confirmed_success=value['confirmed_success'],legal_complete=value['legal_complete'],illegal=value['illegal'],technical_unknown=value['technical_unknown'],source=str(path.relative_to(ROOT)),source_sha256=sha256(path),successes=value.get('successes',[])))
# Explicit cadence metadata is the authority for the original three K settings.
for r in rows:
 if r['experiment']=='原权重提频':assert r['K'] in (3,6,12)
result=dict(utc=time.time(),rows=rows,pending=pending,scope='Current session selected completed development matrix only; repeated old8/fresh8 are not independent new families and success counts must not be pooled into a performance estimate. Staged/in-progress candidates are omitted. No final test read.',final_test_opened=False)
atomic_json(ROOT/'development_matrix_v9.json',result)
with (ROOT/'development_matrix_v9.csv').open('w') as f:
 writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");writer.writeheader();writer.writerows(rows)
lines=['|已完成变体|角色/组|H/K|严格成功/机会|合法|非法|未知|','|---|---|---|---:|---:|---:|---:|']
for r in rows:lines.append(f"|{r['experiment']} {r['variant']}|{r['role']} {r['cohort']}|{r['H']}/{r['K']}|{r['confirmed_success']}/{r['opportunities']}|{r['legal_complete']}|{r['illegal']}|{r['technical_unknown']}|")
(ROOT/'development_matrix_v9.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(dict(rows=len(rows),pending=pending)))
