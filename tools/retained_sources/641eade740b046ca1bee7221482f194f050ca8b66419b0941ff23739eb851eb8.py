"""Publish closed learning/evaluation evidence with distinct completion states."""
import gzip,json,shutil
from pathlib import Path
import h5py,numpy as np
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import export_evaluation
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01';training=read(ROOT/'sensor_teacher01_local_training_complete.json');assert training['complete'];receipts=[]
auditpath=ROOT/'sensor_teacher01_local_audit_v1/summary.json';audit=read(auditpath) if auditpath.exists() else None
if audit:assert audit['complete'] and audit['all_attempts_reaped']
def copy(p,target=None):
 target=target or out/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);assert p.stat().st_size<16*2**20
 if p.suffix in ['.log','.jsonl']:
  target=target.with_suffix(target.suffix+'.gz')
  with p.open('rb') as src,target.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as dst:shutil.copyfileobj(src,dst)
 else:shutil.copy2(p,target)
 receipts.append(dict(source=str(p),source_sha256=sha256(p),published=str(target.relative_to(out)),published_sha256=sha256(target)))
for role in 'AB':
 run=ROOT/f'sensor_teacher01_local_{role}_e60_attempt01';assert read(run/'project_exit.json')['children_reaped']
 for p in sorted(run.rglob('*')):
  if p.is_file() and not p.is_symlink() and p.suffix in ['.json','.jsonl','.log','.png']:copy(p)
 copy(ROOT/f'sensor_teacher01_local_{role}_final_audit.json')
if audit:
 for row in read(ROOT/'sensor_teacher01_local_eval_transition01.json')['attempts']:
  run=Path(row['root']);assert read(run/'project_exit.json')['children_reaped'];export_evaluation(run,out/run.relative_to(ROOT))
  for case in read(run/'plan.json')['cases']:
   p=run/case['name'];result=read(p/'result.json') if (p/'result.json').exists() else {}
   if not result.get('software_complete') or not result.get('legal'):continue
   values={}
   with h5py.File(p/'numeric.h5') as f:
    tr=f['episode/transition']
    for key in ['step_id','time_before_s','time_after_s','target_after_rad','expert_shadow_command']:values[key]=tr[key][:]
    values['native_complete']=tr['native_success_diagnostic/complete'][:]
    for when in ['before','after']:values['joint_position_'+when]=tr[f'diagnostics_{when}/joint_position_rad'][:]
   assert not values['expert_shadow_command'].any();np.savez_compressed(out/p.relative_to(ROOT)/'authority_inputs.npz',**values)
 for p in auditpath.parent.glob('*'):
  if p.is_file():copy(p)
for name in ['sensor_teacher01_local_training_complete.json','sensor_teacher01_local_online_geometry_audit.json','sensor_teacher01_local_learning_transition01.json','sensor_teacher01_local_eval_transition01.json','sensor_teacher01_source_installation.json','sensor_teacher01_learning_decision.json','sensor_teacher01_native_replay.json','sensor_teacher01_source_diagnostics.json','sensor_teacher01_source_diagnostics_retired_v1.json','sensor_teacher01_parent_fit_cpu.json','sensor_teacher01_trained_fit_cpu.json','sensor_teacher01_oldcenter_endpoint_diagnostic.json','sensor_teacher01_trained_endpoint_diagnostic.json','sensor_teacher01_cpu_transition.json','development_matrix_v5.json','development_matrix_v5.csv','development_matrix_v5.md']:
 p=ROOT/name
 if p.exists():copy(p)
for p in (ROOT/'staging/sensor_teacher01_learning').rglob('*'):
 if p.is_file() and p.suffix in ['.py','.json','.log']:copy(p)
for name in ['sensor_teacher01_rollout_label_diagnostics.py','sensor_teacher01_rollout_label_diagnostics_retired_v1.py','sensor_teacher01_source_diagnostics.log','sensor_teacher01_source_diagnostics_retired_v1.log','sensor_teacher01_fit_cpu.py','sensor_teacher01_endpoint_diagnostic.py','sensor_teacher01_native_replay.py','sensor_teacher01_native_replay.log','advance_sensor_teacher01_cpu.py','publish_sensor_teacher01_results.py','publish_sensor_teacher01_progress_failed_v1.py','prepare_sensor_teacher01_publisher.py','commit_sensor_teacher01_progress.py','build_development_matrix_v5.py']:
 p=ROOT/'staging'/name
 if p.exists():copy(p)
title='## 2026-12-04 实际传感教师118池60轮学习完成，'+('32自主开发闭合' if audit else '32自主开发进行中')
summary=title+'\n\n'
if audit:
 for r in audit['cohorts']:summary+=f"{r['role']} {r['cohort']}严格{r['confirmed_success']}/8，合法{r['legal_complete']}、非法{r['illegal']}、技术未知{r['technical_unknown']}。"
 summary+='均为已打开开发，不能称独立终测。\n\n'
for r in training['rows']:
 summary+=f"{r['role']}60完整轮/{r['actual_adapter_updates']}实际更新，正梯度{r['positive_gradient_optimizer_updates']}、零梯度{r['zero_gradient_optimizer_updates']}；末轮SHA {r['backend_sha256']}。"
summary+=f"24983实际执行标签和17160中心门正值标签各60不同更新，原前端/原后端所有张量冻结。两学习owner已回收，认证并集{training['owner_union_s']/60:.3f}分钟，含门禁/验证/等待，非GPU小时。\n\n"
summary+='原110训练加8条新登记、真实传感条件教师完整示范，6验证保持；原22422标签、mask、30样本affine、原冻结完整父本及共同初始化、中心MLP197→256→256→29、修复估计/DDIM16/执行器保持。新增2561实际执行标签、其中1394中心门正值；数据及更新数同时变化，不能称等更新对照。无未执行建议overlay。124匹配缓存完成，116旧缓存所有输入/张量/视觉/父本/采样核验后仅重绑定数据SHA，8新源重新生成。\n\n'
if audit:
 for r in audit['timing']:
  if r['phase']=='all':
   t=r['observation_to_next_observation_s'];summary+=f"{r['role']}完整暖态循环p50/p95 {t['p50']*1000:.2f}/{t['p95']*1000:.2f}ms；"
 summary+=f"自主开发owner并集{audit['owner_union_s']/60:.3f}分钟，全部回收。\n\n"
else:summary+='两角色各16完整自主开发接续，按近期实测预计另15–25分钟；当前不报告尚未闭合的成功率。\n\n'
summary+='A H24/K6、B真正H12/K3，DDIM16；仿真前端10/20Hz、反馈/动作60Hz、物理120Hz，不代表墙钟实时。433真实新示范CUDA加载、临时2步、初始raw/冻结core状态及零门保持通过；临时更新不计正式年龄。串行nominal复核最大差约1.03e-6rad。\n\n'
if audit:
 summary+='本轮各组完整开发、合法配对、失败阶段与真实时延分别审计；重复打开开发不能称独立终测，不以教师8/8替代学生成功率。下一学习决定以完整自主结果为依据。\n\n'
else:summary+='训练完成后已接续两角色各16完整自主开发，尚无本轮闭合自主结果。\n\n'
summary+='并行CPU已独立重放全部8条实际教师完整循环历史，原始输出逐值一致；实际原生归一化动作、执行后弧度目标及达到关节状态分别核验。离线源诊断v1误把归一化submitted_action与弧度相减，已退役保留并修正；原训练始终取target_after_rad，无标签或训练变动。数值发布首版读取不存在的expert_raw_mean而停止，原脚本保留；实际字段为expert_raw_policy_mean_before_clip，后续独立重放已显式核验。\n\n'
summary+='80–90%未实现，最终291203200–231继续封存。正式原A/B及全部候选、源数据和失败保留；代码、轻量数值与完整实际更新回执发布大仓，权重/HDF5/RGB-D/视频/缓存留本机。\n\n'
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
 p=PROJECT/name
 if title not in p.read_text():p.write_text(summary+p.read_text())
p=out/'README.md'
if title not in p.read_text():p.write_text(summary+p.read_text())
p=PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md';content=p.read_text()
if title not in content:content+='\n'+summary
start=content.index('截至12月4日');end=content.index('截至目前的完整开发矩阵',start)
overview=f"截至12月4日，实际传感教师118池A/B各60完整轮/10331实际更新已完成；学习owner并集{training['owner_union_s']/60:.3f}分钟。"
if audit:overview+=''.join(f"{r['role']} {r['cohort']}严格{r['confirmed_success']}/8；" for r in audit['cohorts'])+'32自主开发已闭合。'
else:overview+='32完整自主开发接续，估计另15–25分钟，非保证。'
overview+='最终32继续封存，80–90%未实现。完成部分以真实回执为准。\n\n'
p.write_text((content[:start]+overview+content[end:]).rstrip()+'\n')
atomic_json(out/('sensor_teacher01_closed_copy_receipts.json' if audit else 'sensor_teacher01_training_copy_receipts.json'),receipts)
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p!=out/'manifest.json'];atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)))
print(json.dumps(dict(copied=len(receipts),files=len(files),autonomy_complete=bool(audit))))
