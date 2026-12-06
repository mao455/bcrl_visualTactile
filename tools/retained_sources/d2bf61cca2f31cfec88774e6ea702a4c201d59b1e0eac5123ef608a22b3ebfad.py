"""Publish closed learning/evaluation evidence with distinct completion states."""
import gzip,json,shutil
from pathlib import Path
import h5py,numpy as np
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import export_evaluation
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01';training=read(ROOT/'reliable_local_r04_training_complete.json');assert training['complete'];receipts=[]
auditpath=ROOT/'reliable_local_r04_audit_v1/summary.json';audit=read(auditpath) if auditpath.exists() else None
if audit:assert audit['complete'] and audit['all_attempts_reaped']
def copy(p,target=None):
 target=target or out/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);assert p.stat().st_size<16*2**20
 if p.suffix in ['.log','.jsonl']:
  target=target.with_suffix(target.suffix+'.gz')
  with p.open('rb') as src,target.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as dst:shutil.copyfileobj(src,dst)
 else:shutil.copy2(p,target)
 receipts.append(dict(source=str(p),source_sha256=sha256(p),published=str(target.relative_to(out)),published_sha256=sha256(target)))
for role in 'AB':
 run=ROOT/f'reliable_local_r04_{role}_e60_attempt01';assert read(run/'project_exit.json')['children_reaped']
 for p in sorted(run.rglob('*')):
  if p.is_file() and not p.is_symlink() and p.suffix in ['.json','.jsonl','.log','.png']:copy(p)
 copy(ROOT/f'reliable_local_r04_{role}_final_audit.json')
if audit:
 for row in read(ROOT/'reliable_local_r04_eval_transition01.json')['attempts']:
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
for name in ['reliable_local_r04_training_complete.json','reliable_local_r04_online_geometry_audit.json','reliable_local_r04_learning_transition01.json','reliable_local_r04_eval_transition01.json','reliable_local_r04_fit_cpu.json','reliable_fit_transition.json','reliable_geometry_audit_preexecution_fix.json','sensor_teacher_stream_cpu_gate.json','sensor_teacher_collection_decision.json','development_matrix_v4.json','development_matrix_v4.csv','development_matrix_v4.md']:
 p=ROOT/name
 if p.exists():copy(p)
for p in (ROOT/'staging/reliable_gate_learning').glob('*.py'):copy(p)
for name in ['audit_reliable_fit.py','advance_reliable_fit.py','publish_reliable_results.py','sensor_teacher_collection_candidate.py','sensor_teacher_collection_candidate_v2.py','audit_sensor_teacher_capture.py','sensor_teacher_collection_candidate_v3.py','check_sensor_teacher_stream_cpu.py','prepare_sensor_teacher_collection.py','launch_sensor_teacher_collection.py','sensor_teacher_pool_candidate.py','build_development_matrix_v4.py','register_sensor_teacher_decision.py']:
 p=ROOT/'staging'/name
 if p.exists():copy(p)
title='## 2026-12-04 传感质量门60轮学习完成，'+('32自主开发闭合' if audit else '32自主开发进行中')
summary=title+'\n\n'
if audit:
 for r in audit['cohorts']:summary+=f"{r['role']} {r['cohort']}严格{r['confirmed_success']}/8，合法{r['legal_complete']}、非法{r['illegal']}、技术未知{r['technical_unknown']}。"
 summary+='均为已打开开发，不能称独立终测。\n\n'
for r in training['rows']:
 summary+=f"{r['role']}60完整轮/{r['actual_adapter_updates']}实际更新，正梯度{r['positive_gradient_optimizer_updates']}、零梯度{r['zero_gradient_optimizer_updates']}；末轮SHA {r['backend_sha256']}。"
summary+=f"原22422实际执行标签和22224质量门正值标签各60不同更新，原前端/原后端所有张量冻结。两学习owner已回收，认证并集{training['owner_union_s']/60:.3f}分钟，含门禁/验证/等待，非GPU小时。\n\n"
summary+='同110训练/6验证、共同初始化、中心MLP197→256→256→29、原affine/nominal/修复估计/DDIM16/执行器；只将局部学习门改为lost<0.5且stale<=4拍，无距离阈值，恢复原实际执行标签，无建议overlay。新增6458个原先因距离门而无局部监督的实际标签；198不可靠拍仍关闭。扩大门会改变远区抓持，不作远区保持声明。\n\n'
if audit:
 for r in audit['timing']:
  if r['phase']=='all':
   t=r['observation_to_next_observation_s'];summary+=f"{r['role']}完整暖态循环p50/p95 {t['p50']*1000:.2f}/{t['p95']*1000:.2f}ms；"
 summary+=f"自主开发owner并集{audit['owner_union_s']/60:.3f}分钟，全部回收。\n\n"
else:summary+='两角色各16完整自主开发接续，按近期实测预计另15–25分钟；当前不报告尚未闭合的成功率。\n\n'
summary+='A H24/K6、B真正H12/K3；仿真前端10/20Hz、反馈/动作60Hz、物理120Hz，不是墙钟实时。待用几何统计脚本复制时残留CENTER_PROFILE，已在执行前修正为实际RELIABLE_PROFILE并保留原稿；不影响原正确训练与部署代码。\n\n'
summary+='本轮质量门不晋升：A1/16对中心门2/16，胜1负2；B1/16对3/16，胜1负3。全116历史CPU条件拟合验证新增范围手MSE约改善4.6–4.7%、全验证约1%，未转化为自主收益。依据完整结果，下一项先做8个新训练初态的实际传感条件专家示范诊断，成功且执行/传感/标签核验通过后才考虑学习，尚未派发或准入。暂存actor接口595帧真实历史CPU检查逐拍几何条件保持，不等于新专家执行。全部本轮owner回收后已启动隔离CUDA线程调度验收；生产运行时仍未安装，无端到端提速结论。\n\n'
summary+='80–90%未实现，最终291203200–231继续封存。正式原A/B及全部候选、源数据和失败保留；代码、轻量数值与完整实际更新回执发布大仓，权重/HDF5/RGB-D/视频/缓存留本机。\n\n'
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
 p=PROJECT/name
 if title not in p.read_text():p.write_text(summary+p.read_text())
p=out/'README.md'
if title not in p.read_text():p.write_text(summary+p.read_text())
p=PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md';content=p.read_text()
if title not in content:content+='\n'+summary
start=content.index('截至12月4日');end=content.index('截至目前的完整开发矩阵',start)
overview=f"截至12月4日，质量门A/B各60完整轮/9311实际更新已完成；学习owner并集{training['owner_union_s']/60:.3f}分钟。"
if audit:overview+=''.join(f"{r['role']} {r['cohort']}严格{r['confirmed_success']}/8；" for r in audit['cohorts'])+'32自主开发已闭合。'
else:overview+='32完整自主开发接续，估计另15–25分钟，非保证。'
overview+='最终32继续封存，80–90%未实现。完成部分以真实回执为准。\n\n'
p.write_text((content[:start]+overview+content[end:]).rstrip()+'\n')
atomic_json(out/('reliable_closed_copy_receipts.json' if audit else 'reliable_training_copy_receipts.json'),receipts)
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json'];atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)))
print(json.dumps(dict(copied=len(receipts),files=len(files),autonomy_complete=bool(audit))))
