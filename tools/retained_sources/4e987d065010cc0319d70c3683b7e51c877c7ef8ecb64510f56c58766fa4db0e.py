"""Publish all actual autonomous estimator-comparison results and predeclared next learning."""
import gzip,json,shutil
from pathlib import Path
import numpy as np,h5py
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import export_evaluation
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01';audit=read(ROOT/'rear_reinitialize_r04_audit_v1/summary.json');assert audit['complete'];receipts=[]
def copy(p,target=None):
 target=target or out/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);assert p.stat().st_size<16*2**20
 if p.suffix in ['.log','.jsonl']:
  target=target.with_suffix(target.suffix+'.gz')
  with p.open('rb') as src,target.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as dst:shutil.copyfileobj(src,dst)
 else:shutil.copy2(p,target)
 receipts.append(dict(source=str(p),source_sha256=sha256(p),published=str(target.relative_to(out)),published_sha256=sha256(target)))
for a in read(ROOT/'rear_reinitialize_r04_eval_transition.json')['attempts']:
 root=Path(a['root']);assert read(root/'project_exit.json')['children_reaped'];export_evaluation(root,out/root.relative_to(ROOT))
 for c in read(root/'plan.json')['cases']:
  p=root/c['name']
  if not (p/'result.json').exists():continue
  result=read(p/'result.json')
  if not result['software_complete'] or not result['legal']:continue
  values={}
  with h5py.File(p/'numeric.h5') as f:
   tr=f['episode/transition']
   for name in ['step_id','time_before_s','time_after_s','target_after_rad','expert_shadow_command']:values[name]=tr[name][:]
   values['native_complete']=tr['native_success_diagnostic/complete'][:]
   for when in ['before','after']:values['joint_position_'+when]=tr[f'diagnostics_{when}/joint_position_rad'][:]
  assert not values['expert_shadow_command'].any();np.savez_compressed(out/p.relative_to(ROOT)/'authority_inputs.npz',**values)
for p in (ROOT/'rear_reinitialize_r04_audit_v1').glob('*'):
 if p.is_file():copy(p)
for name in ['rear_reinitialize_r04_online_geometry_audit.json','rear_reinitialize_r04_eval_transition.json','rear_reinitialize_r04_transition.json','local_feedback_r04_gate_stage.json','local_feedback_r04_gate_stage_v2.json','local_feedback_r04_gate_stage_v1_invalid.json','local_feedback_r04_stage_diagnostic.json','development_matrix_v2.json','development_matrix_v2.csv']:
 if (ROOT/name).exists():copy(ROOT/name)
for folder,dest in [('rear_reinit','staged_rear_reinitialization'),('rear_reinit_learning','staged_rear_reinitialization_learning')]:
 for p in (ROOT/'staging'/folder).rglob('*'):
  if p.is_file() and p.suffix in ['.py','.json']:copy(p,out/dest/p.relative_to(ROOT/'staging'/folder))
for name in ['audit_r04_gate_stage.py','audit_r04_gate_stage_v2.py','development_matrix_v2.py','publish_rear_reinitialize_closed.py']:copy(ROOT/'staging'/name,out/'reproduction_scripts'/name)
for name in ['r04_gate_stage.log','r04_gate_stage_v2.log','rear_reinitialize_r04_transition.log']:copy(ROOT/'staging'/name,out/'reproduction_logs'/name)
summary='## 2026-12-04 同权重重初始化32开发闭合\n\n'
for row in audit['cohorts']:
 p=row['paired'];summary+=f"{row['role']} {row['cohort']}严格{row['confirmed_success']}/8、合法{row['legal_complete']}/8、非法{row['illegal']}、未知{row['technical_unknown']}；相对相同R04权重原估计器，合法配对胜{p.get('wins',0)}负{p.get('losses',0)}、同成{p.get('both_success',0)}、同败{p.get('both_failure',0)}。"
summary+='两个已打开开发集分列，不是独立终测，80–90%目标仍未实现。\n\n'
for row in audit['summaries']:
 t=next(x for x in audit['timing'] if x['role']==row['role'] and x['phase']=='all')['observation_to_next_observation_s'];summary+=f"{row['role']}完整暖态循环p50/p95 {t['p50']*1000:.2f}/{t['p95']*1000:.2f}ms；"
summary+=f"全部owner回收，认证并集{audit['owner_union_s']/60:.3f}分钟，非GPU小时。{audit['initial_pairs']}组可观测配对{audit['initial_exact']}逐值同、{audit['initial_within_1e5']}在1e-5内；非PhysX隐藏状态重放。源/权重/原归一化/DDIM16/HK与动作执行保持，只启用当前传感失锁重初始化；估计恢复不等于自主恢复。\n\n"
geo=read(ROOT/'rear_reinitialize_r04_online_geometry_audit.json');summary+=f"实际合法回合记录{sum(len(r['reinitialization_attempts']) for r in geo['rows'])}次重初始化尝试，接受/拒绝与每拍条件另存；全程误差与近孔误差分列。原R04门控诊断v1混用了拍前gate与拍后距离，已明确退役并保留，v2使用同拍diagnostics_before重建；没有据错误计数训练或改控制。\n\n"
next_decision=ROOT/'reinitialized_local_r04_learning_decision.json'
if next_decision.exists():
 decision=read(next_decision);copy(next_decision)
 if decision['proceed']:
  summary+='下一项已登记同110训练/6验证、同原完整父本与相同60完整轮/9311更新的匹配估计学习；重初始化估计器写入checkpoint部署合同，几何归一化与nominal逐SHA复用。GPU验收的冻结历史复用只优化训练执行，0额外专家标签。此处仅登记/启动状态，不能称新学习或评估完成。\n\n'
  for name in ['reinitialized_local_r04_jobs.json','reinitialized_local_r04_learning_transition.json']:
   if (ROOT/name).exists():copy(ROOT/name)
  for role in 'AB':
   root=ROOT/f'reinitialized_local_r04_{role}_e60_attempt01'
   for name in ['registration.json','session.json','matched_offline_planning.json','frozen_visual_io.json']:
    if (root/name).exists():copy(root/name)
summary+='原始A/B及所有候选、合法池和失败保留；最终291203200–231未打开，大权重/HDF5/RGB-D/视频与缓存留本机，公开轻量数值、命令与源码。\n\n'
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
 p=PROJECT/name
 if summary.splitlines()[0] not in p.read_text():p.write_text(summary+p.read_text())
for p in [PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md',out/'README.md']:
 if summary.splitlines()[0] not in p.read_text():p.write_text((summary+p.read_text() if p.name=='README.md' else p.read_text()+'\n'+summary).rstrip()+'\n')
atomic_json(out/'rear_reinitialize_closed_copy_receipts.json',receipts)
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json'];atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)));print(json.dumps(dict(copied=len(receipts),files=len(files),bytes=sum(x['bytes'] for x in files))))
