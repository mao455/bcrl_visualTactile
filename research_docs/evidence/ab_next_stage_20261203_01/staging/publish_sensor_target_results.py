"""Publish actual sensor-target learning; autonomy only after its audit closes."""
import gzip,json,shutil,time
from pathlib import Path
import h5py,numpy as np
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import export_evaluation
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01';training=read(ROOT/'sensor_target_r04_training_complete.json');assert training['complete'];receipts=[]
auditpath=ROOT/'sensor_target_r04_audit_v1/summary.json';audit=read(auditpath) if auditpath.exists() else None
if audit:assert audit['complete']
def copy(p,target=None):
 target=target or out/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);assert p.stat().st_size<16*2**20
 if p.suffix in ['.log','.jsonl']:
  target=target.with_suffix(target.suffix+'.gz')
  with p.open('rb') as src,target.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as dst:shutil.copyfileobj(src,dst)
 else:shutil.copy2(p,target)
 receipts.append(dict(source=str(p),source_sha256=sha256(p),published=str(target.relative_to(out)),published_sha256=sha256(target)))
for role in 'AB':
 run=ROOT/f'sensor_target_r04_{role}_e60_attempt01';assert read(run/'project_exit.json')['children_reaped']
 for p in sorted(run.rglob('*')):
  if p.is_file() and not p.is_symlink() and p.suffix in ['.json','.jsonl','.log','.png']:copy(p)
 copy(ROOT/f'sensor_target_r04_{role}_final_audit.json')
if audit:
 for row in read(ROOT/'sensor_target_r04_eval_transition01.json')['attempts']:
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
for name in ['sensor_target_r04_training_complete.json','sensor_target_r04_online_geometry_audit.json','sensor_target_r04_learning_transition01.json','sensor_target_r04_eval_transition01.json','sensor_target_r04_fit_cpu.json','reliable_gate_coverage_cpu.json','reliable_local_r04_learning_decision.json','reliable_gate_installation.json','reliable_local_r04_jobs_attempt01.json','reliable_local_r04_learning_transition01.json','reliable_local_r04_eval_transition01.json','development_matrix_v3.json','development_matrix_v3.csv','development_matrix_v3.md']:
 p=ROOT/name
 if p.exists():copy(p)
for folder in ['repaired_sensor_thread_benchmark01','repaired_sensor_thread_benchmark02','staging/reliable_gate','sensor_lane_executor_cpu_gate01','staging/sensor_thread_runtime','staging/reliable_gate_learning']:
 for p in (ROOT/folder).glob('*'):
  if p.is_file() and p.suffix in ['.py','.json','.log']:copy(p)
for name in ['benchmark_repaired_sensor_threads.py','benchmark_repaired_sensor_threads_v2.py','benchmark_repaired_sensor_threads_v2.log','audit_reliable_gate_coverage.py','stage_reliable_gate_candidate.py','audit_sensor_target_fit.py','publish_sensor_target_results.py','stage_reliable_learning.py','install_reliable_gate.py','stage_sensor_thread_runtime.py','build_development_matrix_v3.py','reliable_gate_regressions.log']:
 p=ROOT/'staging'/name
 if p.exists():copy(p)
for p in (ROOT/'staging/sensor_target_learning').glob('*.py'):copy(p)
for role in 'AB':
 run=ROOT/f'reliable_local_r04_{role}_e60_attempt01'
 for name in ['registration.json','local_feedback_gate.json','project_job_started.json','pipeline_status.json']:
  p=run/name
  if p.exists():copy(p)
 p=run/role/'backend'/role/'training/progress.json'
 if p.exists():copy(p,out/run.relative_to(ROOT)/'launch_progress_snapshot.json')
title='## 2026-12-04 传感一致监督60轮学习完成，'+('32自主开发闭合' if audit else '32自主开发进行中')
summary=title+'\n\n'
if audit:
 for r in audit['cohorts']:summary+=f"{r['role']} {r['cohort']}严格{r['confirmed_success']}/8，合法{r['legal_complete']}、非法{r['illegal']}、技术未知{r['technical_unknown']}。"
 summary+='均为已打开开发，不能称独立终测。\n\n'
for r in training['rows']:
 summary+=f"{r['role']}60完整轮/{r['actual_adapter_updates']}更新，正梯度{r['positive_gradient_optimizer_updates']}、零梯度{r['zero_gradient_optimizer_updates']}；末轮SHA {r['backend_sha256']}。"
summary+=f"原22422监督mask拍和15766门正值拍各60不同更新；目标是未执行传感条件教师均值，原实际标签另保留，6验证仍用原实际标签；无新增前缀监督。原前端/原后端所有张量冻结。两学习owner已回收，认证并集{training['owner_union_s']/60:.3f}分钟，含门禁/验证/等待，非GPU小时。\n\n"
if audit:
 for r in audit['timing']:
  if r['phase']=='all':
   t=r['observation_to_next_observation_s'];summary+=f"{r['role']}完整暖态循环p50/p95 {t['p50']*1000:.2f}/{t['p95']*1000:.2f}ms；"
 summary+=f"自主开发owner并集{audit['owner_union_s']/60:.3f}分钟，全部回收。\n\n"
else:summary+='两角色各16完整自主开发已自动接续，预计另15–25分钟，依据真实进度修订；此处不报告尚未闭合的成功率。\n\n'
summary+='A H24/K6、B真正H12/K3、DDIM16、原affine/执行器保持；前端仿真10/20Hz、反馈/动作60Hz、物理120Hz，不是墙钟实时。\n\n'
summary+='完整两条训练历史的CPU几何估计2线程测速通过：双lane中位/P95由52.40/57.31ms降至37.18/43.12ms，全部条件和除计时外估计记录逐值一致；不含传输、策略、渲染/物理，尚未部署，不称端到端加速。首尝试比较器误包含quality.fit_s计时字段而失败，原件保留，修正版只剔除wall_s/fit_s。\n\n'
summary+='本轮目标替换不晋升：A相对原执行标签中心门0/16对2/16，胜0负2；B1/16对3/16，胜1负3。完整116历史条件拟合改善未执行建议目标，但原执行标签验证手MSE退化，不能冒充闭环收益。\n\n'
summary+='依据闭合结果，11:09启动仅按传感可靠性开门的对照：恢复原22422实际执行专家标签，原110训练/6验证、共同初始化、中心MLP结构及全部冻结父本保持；lost<0.5且stale<=4拍时门为1，无距离阈值。门正值15766→22224，新增6458个原有实际执行标签；198不可靠拍仍关闭。60完整轮/9311更新预算不变。源码在上一轮owner全部回收后安装，80回归与595帧A/B实际CUDA临时更新检查通过。11:12两角色已有1504–1568次正式更新，预计11:23–11:28完成双路学习，完整32自主开发另15–25分钟，非保证。此时没有本候选自主收益。\n\n'
summary+='CPU线程调度完整API检查也已闭合：含包复制的双lane中位/P95串行52.08/57.64ms、并行47.45/57.92ms；条件及非计时估计记录保持。该单次序检查没有支持稳定P95改善；仍未安装运行时、未完成GPU门禁或端到端加速。\n\n'
summary+='80–90%未实现；最终291203200–231保持封存，新基线取消。正式原A/B及全部候选、数据、失败保留；发布源码、轻量数值及完整更新回执，权重/HDF5/RGB-D/视频/缓存留本机。\n\n'
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
 p=PROJECT/name
 if title not in p.read_text():p.write_text(summary+p.read_text())
p=out/'README.md'
if title not in p.read_text():p.write_text(summary+p.read_text())
p=PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md';text=p.read_text()
if title not in text:text+='\n'+summary
first=text.index('截至12月4日');end=text.index('截至目前的完整开发矩阵',first)
overview='截至12月4日，传感一致监督两角色各60完整轮/9311更新已完成；学习owner并集'+f"{training['owner_union_s']/60:.3f}分钟。"
if audit:overview+=''.join(f"{r['role']} {r['cohort']}严格{r['confirmed_success']}/8；" for r in audit['cohorts'])+'32自主开发已闭合。'
else:overview+='32完整自主开发进行中，预计另15–25分钟，非保证。'
overview+='最终32继续封存；80–90%未实现。原始训练估计保留，已完成部分以真实回执为准。\n\n'
p.write_text((text[:first]+overview+text[end:]).rstrip()+'\n')
atomic_json(out/('sensor_target_closed_copy_receipts.json' if audit else 'sensor_target_training_copy_receipts.json'),receipts)
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json'];atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)))
print(json.dumps(dict(copied=len(receipts),files=len(files),autonomy_complete=bool(audit))))
