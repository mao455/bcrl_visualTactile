"""Publish audited learning and both complete opened development cohorts."""
import gzip,json,shutil
from pathlib import Path
import h5py,numpy as np
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import export_evaluation
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01';receipts=[]
training=read(ROOT/'local_feedback_r04_training_complete.json');assert training['complete']
audit=read(ROOT/'local_feedback_r04_audit_v1/summary.json');assert audit['complete']
assert read(ROOT/'local_feedback_r04_completed_audits.json')['finished_utc']
assert read(ROOT/'local_feedback_r04_fit_transition.json')['exit_code']==0

def copy(p,target=None):
 target=target or out/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);assert p.stat().st_size<16*2**20
 if p.suffix in ['.log','.jsonl']:
  target=target.with_suffix(target.suffix+'.gz')
  with p.open('rb') as src,target.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as dst:shutil.copyfileobj(src,dst)
 else:shutil.copy2(p,target)
 receipts.append(dict(source=str(p),source_sha256=sha256(p),published=str(target.relative_to(out)),published_sha256=sha256(target)))
for role in 'AB':
 root=ROOT/f'local_feedback_r04_{role}_e60_attempt01';assert read(root/'project_exit.json')['children_reaped']
 for p in sorted(root.rglob('*')):
  if p.is_file() and not p.is_symlink() and p.suffix in ['.json','.jsonl','.log','.png']:copy(p)
 copy(ROOT/f'local_feedback_r04_{role}_final_audit.json')
 for root in sorted(ROOT.glob(f'local_feedback_r04_eval_{role}_e60_attempt*')):
  assert read(root/'project_exit.json')['children_reaped'];export_evaluation(root,out/root.relative_to(ROOT))
  if not (root/'project_complete.json').exists():continue
  for case in read(root/'plan.json')['cases']:
   p=root/case['name'];result=read(p/'result.json')
   if not result['software_complete'] or not result['legal']:continue
   values={}
   with h5py.File(p/'numeric.h5') as f:
    tr=f['episode/transition']
    for name in ['step_id','time_before_s','time_after_s','target_after_rad','expert_shadow_command']:values[name]=tr[name][:]
    values['native_complete']=tr['native_success_diagnostic/complete'][:]
    for when in ['before','after']:values['joint_position_'+when]=tr[f'diagnostics_{when}/joint_position_rad'][:]
   assert not values['expert_shadow_command'].any();np.savez_compressed(out/p.relative_to(ROOT)/'authority_inputs.npz',**values)
for p in (ROOT/'local_feedback_r04_audit_v1').glob('*'):
 if p.is_file():copy(p)
for name in ['local_feedback_r04_training_complete.json','local_feedback_r04_eval_transition.json','local_feedback_r04_fit_cpu.json','local_feedback_r04_online_geometry_audit.json','local_feedback_r04_completed_audits.json','local_feedback_r04_fit_transition.json','r04_common_nominal_audit.json','r04_learning_transition03.json']:copy(ROOT/name)
for p in (ROOT/'sensor_geometry_reinitialize_r04_v1').glob('*.json'):copy(p)
for name in ['audit_local_feedback_r04_training.py','audit_local_feedback_r04_complete.py','prepare_local_feedback_r04_eval.py','advance_local_feedback_r04_eval.py','audit_local_feedback_r04_eval.py','audit_r04_online_geometry.py','audit_local_feedback_r04_fit.py','advance_r04_fit_cpu.py','advance_r04_completed_audits.py','audit_r04_common_nominal.py','prepare_reinitialize_r04_cache.py','audit_reinitialize_r04_cache.py','publish_r04_closed.py']:
 copy(ROOT/'staging'/name,out/'reproduction_scripts'/name)
for name in ['r04_learning_v3.log','local_feedback_r04_evaluation.log','r04_fit_cpu.log','r04_completed_audits.log','r04_common_nominal.log','reinitialize_r04_cache.log','reinitialize_r04_accuracy.log']:copy(ROOT/'staging'/name,out/'reproduction_logs'/name)
for folder,destination in [('final_evaluation','staged_final_contract'),('rear_reinit','staged_rear_reinitialization'),('rear_reinit_learning','staged_rear_reinitialization_learning'),('frozen_history','staged_frozen_history')]:
 for p in (ROOT/'staging'/folder).rglob('*'):
  if p.is_file() and p.suffix in ['.py','.json']:copy(p,out/destination/p.relative_to(ROOT/'staging'/folder))
summary='## 2026-12-04 R04局部反馈110池学习与两组开发闭合\n\n'
for r in audit['cohorts']:
 summary+=f"{r['role']} {r['cohort']}严格成功{r['confirmed_success']}/8、合法{r['legal_complete']}/8、非法{r['illegal']}、技术未知{r['technical_unknown']}；"
summary+='这是两个已打开开发集，不是独立终测；不替换非法初态或重跑物理失败。80–90%研究目标仍未实现。\n\n'
for r in training['rows']:
 summary+=f"{r['role']}固定60完整轮、实际{r['actual_adapter_updates']}优化器更新（正梯度{r['positive_gradient_optimizer_updates']}、零梯度{r['zero_gradient_optimizer_updates']}），{r['gradient_eligible_population']}门正值合法tick各{r['eligible_minimum_distinct_updates']}不同更新；原前端与原后端全部逐值冻结。"
summary+=f"两学习owner并集{training['owner_union_s']/60:.3f}分钟；开发owner并集{audit['owner_union_s']/60:.3f}分钟，含等待/缓存/验证，非GPU小时；全部owner已回收。新110相对旧92数据及更新数均变化，非等更新因果对照。\n\n"
for r in audit['cohorts']:
 p=r['paired'];summary+=f"{r['role']} {r['cohort']}对原92局部头合法配对{p['n']}，胜{p.get('wins',0)}负{p.get('losses',0)}，保守95%界{p.get('conservative_paired95_pp')}pp；"
summary+=f"{audit['initial_pairs']}可观测初态对中{audit['initial_exact']}逐值同、{audit['initial_within_1e5']}在1e-5内；不是隐藏状态精确重放。\n\n"
for r in audit['summaries']:
 t=next(x for x in audit['timing'] if x['role']==r['role'] and x['phase']=='all')['observation_to_next_observation_s'];summary+=f"{r['role']}完整暖态循环p50/p95 {t['p50']*1000:.2f}/{t['p95']*1000:.2f}ms；"
summary+='仿真前端A H24/K6 10Hz、B真正H12/K3 20Hz，后端/动作60Hz，物理120Hz，不是墙钟实时。DDIM16与原动作/归一化保持。\n\n'
summary+='196个共同role/source完整nominal所有张量逐值一致。新510帧CUDA加载/临时2步/零门全状态检查通过，临时步排除正式年龄。离线可选重初始化同116源缓存完成，门正值训练标签10478→10791；新18纠偏合法近60mm位置P95 68.648→0.591mm，原6验证不变。仍未安装此可选运行变体，没有自主收益结论；当前R04训练和评估使用原估计器。全程远段误差、零门标签和失败保留。\n\n'
summary+='最终291203200–231继续封存。终测审计器已用16条既有开发记录（含1非法、3成功）及未知/失败合成记账检查，未开启终测。实际完整pair与SHA、更新回执、数据/缓存及全部失败随证据公开；大权重、原始HDF5、RGB-D、视频与缓存留本机。\n\n'
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
 p=PROJECT/name
 if summary.splitlines()[0] not in p.read_text():p.write_text(summary+p.read_text())
for p in [PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md',out/'README.md']:
 if summary.splitlines()[0] not in p.read_text():p.write_text((summary+p.read_text() if p.name=='README.md' else p.read_text()+'\n'+summary).rstrip()+'\n')
atomic_json(out/'r04_closed_copy_receipts.json',receipts)
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json'];assert max(x['bytes'] for x in files)<16*2**20
atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)))
print(json.dumps(dict(copied=len(receipts),files=len(files),bytes=sum(x['bytes'] for x in files))))
