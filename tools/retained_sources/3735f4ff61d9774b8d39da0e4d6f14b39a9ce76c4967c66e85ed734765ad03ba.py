"""Publish completed matched-estimator autonomy and the next bounded center-gate run."""
import gzip,json,shutil,time
from pathlib import Path
import numpy as np,h5py
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import export_evaluation
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01';audit=read(ROOT/'reinitialized_local_r04_audit_v1/summary.json');assert audit['complete'];receipts=[]
def copy(p,target=None):
 target=target or out/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);assert p.stat().st_size<16*2**20
 if p.suffix in ['.log','.jsonl']:
  target=target.with_suffix(target.suffix+'.gz')
  with p.open('rb') as src,target.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as dst:shutil.copyfileobj(src,dst)
 else:shutil.copy2(p,target)
 receipts.append(dict(source=str(p),source_sha256=sha256(p),published=str(target.relative_to(out)),published_sha256=sha256(target)))
for a in read(ROOT/'reinitialized_local_r04_eval_transition03.json')['attempts']:
 root=Path(a['root']);assert read(root/'project_exit.json')['children_reaped'];export_evaluation(root,out/root.relative_to(ROOT))
 for c in read(root/'plan.json')['cases']:
  p=root/c['name'];result=read(p/'result.json')
  if not result['software_complete'] or not result['legal']:continue
  values={}
  with h5py.File(p/'numeric.h5') as f:
   tr=f['episode/transition']
   for name in ['step_id','time_before_s','time_after_s','target_after_rad','expert_shadow_command']:values[name]=tr[name][:]
   values['native_complete']=tr['native_success_diagnostic/complete'][:]
   for when in ['before','after']:values['joint_position_'+when]=tr[f'diagnostics_{when}/joint_position_rad'][:]
  assert not values['expert_shadow_command'].any();np.savez_compressed(out/p.relative_to(ROOT)/'authority_inputs.npz',**values)
for p in (ROOT/'reinitialized_local_r04_audit_v1').glob('*'):
 if p.is_file():copy(p)
for name in ['reinitialized_local_r04_online_geometry_audit.json','reinitialized_local_r04_eval_transition03.json','reinitialized_local_r04_learning_transition03.json','center_local_r04_learning_decision.json','center_gate_installation.json','center_local_r04_jobs_attempt01.json','local_proposal_support_v1.json','zero_gate_pair_drift_v1.json','initial_input_drift_v1.json','initial_input_drift_v2.json']:
 copy(ROOT/name)
for folder,destination in [('center_gate','staged_center_gate'),('center_gate_learning','staged_center_gate_learning')]:
 for p in (ROOT/'staging'/folder).rglob('*'):
  if p.is_file() and p.suffix in ['.py','.json','.log']:copy(p,out/destination/p.relative_to(ROOT/'staging'/folder))
for name in ['audit_local_proposal_support.py','audit_zero_gate_pair_drift.py','audit_initial_input_drift.py','audit_initial_input_drift_attempt01.py','audit_initial_input_drift_v1.py','publish_reinitialized_closed.py']:
 copy(ROOT/'staging'/name,out/'reproduction_scripts'/name)
for name in ['local_proposal_support_v1.log','zero_gate_pair_drift_v1.log']:
 copy(ROOT/'staging'/name,out/'reproduction_logs'/name)
for role in 'AB':
 root=ROOT/f'center_local_r04_{role}_e60_attempt01'
 for name in ['registration.json','session.json','matched_offline_planning.json','frozen_visual_io.json','nominal_reuse.json','local_feedback_gate.json']:
  if (root/name).exists():copy(root/name)
atomic_json(out/'center_local_r04_learning_launch_snapshot.json',dict(snapshot_utc=time.time(),transition=read(ROOT/'center_local_r04_learning_transition01.json'),scope='Actual launch snapshot, not proof of completed training'))
summary='## 2026-12-04 匹配估计32开发闭合，中心距离门学习启动\n\n'
for r in audit['cohorts']:
 p=r['paired'];summary+=f"{r['role']} {r['cohort']}严格{r['confirmed_success']}/8，合法{r['legal_complete']}、非法{r['illegal']}、技术未知{r['technical_unknown']}；对同R04权重仅重初始化的开发参照，胜{p.get('wins',0)}负{p.get('losses',0)}。"
summary+='两组均为已打开开发，不是独立终测，未建立可靠晋升，80–90%目标仍未实现。\n\n'
for row in audit['summaries']:
 t=next(x for x in audit['timing'] if x['role']==row['role'] and x['phase']=='all')['observation_to_next_observation_s'];summary+=f"{row['role']}完整暖态循环p50/p95 {t['p50']*1000:.2f}/{t['p95']*1000:.2f}ms；"
summary+=f"评估owner并集{audit['owner_union_s']/60:.3f}分钟，全部回收，非GPU小时。每拍真实输入/计划/动作计数、专家禁用和100mm布局通过。仿真前端A10Hz/B20Hz，反馈与动作60Hz、物理120Hz，墙钟未实时。\n\n"
summary+='05:39中心距离门两角色开始真实CUDA加载/短更新门禁，之后同110训练/6验证、同原冻结父本和60轮/9311更新，仅训练局部头。原估计修复/affine/nominal/DDIM16不变；真实近中心大角度标签覆盖10791→15766。门仅使用估计中心平移距离，完整旋转误差仍入网络；失锁/陈旧规则保持。旧数据反事实门可提前2–18拍，不能保证抓持不变。9项聚焦CPU检查通过，595帧CPU真实历史检查另存；此处不声称正式新训练或闭环已完成。预计训练12–20分钟、开发另15–25分钟，非保证。\n\n'
summary+='同旧R04权重的原估计/重初始化30对只读诊断：30个扩散起点逐值同，4个首拍已保存数值观测全同，但30首计划均不同；未保存原RGB-D/编码特征，差异原因未判定，不作个例因果保持声明。实际paired_queue_assignments证实每回合准入重置一次采样种子，重规划不重置；初版仅检查备用helper而误判生命周期，已退役保留v1，v2更正。无新增物理/学习。初版比较器把RNG字典当Tensor失败，原脚本保留，修正后30对完成。\n\n'
summary+='条件历史分析未发现几何clip10触发，父本过边界且教师偏差显著的比例较低，暂不改归一化或输出映射。最终291203200–231保持封存；正式A/B、所有候选/数据/失败保留。发布代码、完整数值回执和失败证据，原始RGB-D/HDF5/视频/权重/缓存留本机。\n\n'
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
 p=PROJECT/name
 if summary.splitlines()[0] not in p.read_text():p.write_text(summary+p.read_text())
for p in [PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md',out/'README.md']:
 if summary.splitlines()[0] not in p.read_text():p.write_text((summary+p.read_text() if p.name=='README.md' else p.read_text()+'\n'+summary).rstrip()+'\n')
atomic_json(out/'reinitialized_closed_copy_receipts.json',receipts)
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json'];atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)));print(json.dumps(dict(copied=len(receipts),files=len(files),bytes=sum(x['bytes'] for x in files))))
