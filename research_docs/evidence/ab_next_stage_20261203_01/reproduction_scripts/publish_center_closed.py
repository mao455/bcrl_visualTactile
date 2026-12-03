"""Publish complete center-gate outcomes and actual causal-history installation/launch."""
import gzip,json,shutil,time
from pathlib import Path
import numpy as np,h5py
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import export_evaluation
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01';audit=read(ROOT/'center_local_r04_audit_v1/summary.json');assert audit['complete'];receipts=[]
def copy(p,target=None):
 target=target or out/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);assert p.stat().st_size<16*2**20
 if p.suffix in ['.log','.jsonl']:
  target=target.with_suffix(target.suffix+'.gz')
  with p.open('rb') as src,target.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as dst:shutil.copyfileobj(src,dst)
 else:shutil.copy2(p,target)
 receipts.append(dict(source=str(p),source_sha256=sha256(p),published=str(target.relative_to(out)),published_sha256=sha256(target)))
for a in read(ROOT/'center_local_r04_eval_transition01.json')['attempts']:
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
for p in (ROOT/'center_local_r04_audit_v1').glob('*'):
 if p.is_file():copy(p)
for name in ['center_local_r04_online_geometry_audit.json','center_local_r04_eval_transition01.json','center_local_r04_learning_transition01.json','history_local_r04_learning_decision.json','history_local_installation.json','history_local_r04_jobs_attempt01.json']:copy(ROOT/name)
for folder,destination in [('history_local','staged_history_local'),('history_local_learning','staged_history_local_learning')]:
 for p in (ROOT/'staging'/folder).rglob('*'):
  if p.is_file() and p.suffix in ['.py','.json','.log']:copy(p,out/destination/p.relative_to(ROOT/'staging'/folder))
for name in ['install_history_local.py','publish_center_closed.py']:copy(ROOT/'staging'/name,out/'reproduction_scripts'/name)
for name in ['history_local_regressions.log','history_local_regressions_attempt02.log','history_local_regressions_pytest.log']:copy(ROOT/'staging'/name,out/'reproduction_logs'/name)
for role in 'AB':
 root=ROOT/f'history_local_r04_{role}_e60_attempt01'
 for name in ['registration.json','session.json','matched_offline_planning.json','frozen_visual_io.json','nominal_reuse.json','local_feedback_gate.json']:
  if (root/name).exists():copy(root/name)
atomic_json(out/'history_local_r04_learning_launch_snapshot.json',dict(snapshot_utc=time.time(),transition=read(ROOT/'history_local_r04_learning_transition01.json'),scope='Actual launch snapshot, not proof of completed training'))
summary='## 2026-12-04 中心距离门32开发闭合，因果短历史学习启动\n\n'
for r in audit['cohorts']:
 summary+=f"{r['role']} {r['cohort']}严格{r['confirmed_success']}/8，合法{r['legal_complete']}、非法{r['illegal']}、技术未知{r['technical_unknown']}。"
summary+='30合法完整、2碰撞拒绝、0技术未知、无启动重试。对匹配估计关键点门，两角色成功总数不变但成功初态更替；A胜1负1、B胜2负2，未建立可靠提升。所有owner已回收。\n\n'
for row in audit['summaries']:
 t=next(x for x in audit['timing'] if x['role']==row['role'] and x['phase']=='all')['observation_to_next_observation_s'];summary+=f"{row['role']}完整暖态循环p50/p95 {t['p50']*1000:.2f}/{t['p95']*1000:.2f}ms；"
summary+=f"评估owner并集{audit['owner_union_s']/60:.3f}分钟，含等待非GPU小时。近60mm位置P95均<0.67mm，但B全程最大位置误差仍323–409mm、旋转近180度、最长陈旧11拍；不能以近段统计掩盖远段失效。\n\n"
summary+='当前因果短历史学习已登记并启动两路：同110训练/6验证、原冻结完整父本、原affine和修复估计缓存、中心距离门、60完整轮/9311更新，只给局部头加入实际过去1/6/12拍几何与存在标志。197→356输入，新159列零初始化，全部共同初始张量保持；固定12拍缓冲无可训练循环参数，前端/原后端冻结。A H24/K6、B真正H12/K3、DDIM16与原执行器保持。前端仿真10/20Hz、反馈/动作60Hz、物理120Hz，未达到墙钟实时。\n\n'
summary+='真实CPU595/476不等长历史的因果、全共同初始化、缺帧/逐拍/整块/双lane核验已通过，未把CPU算术容差称逐值一致。安装前确认前轮owner回收并校验原源码SHA，GPU真实595帧加载/2次临时更新/历史列学习/完整与分块动作检查作为训练前门禁；临时步排除正式年龄。首回归调用缺tests模块搜索路径失败，保留原日志；修正PYTHONPATH后unittest只发现4项；随后pytest实际48项全部通过。预计双路学习15–25分钟，完整32开发另15–25分钟，随实测更新，非保证。\n\n'
summary+='这是基于完整自主结果后的有界学习假设，专家历史依赖和线性验证小幅改善均不是因果证明或学生收益。80–90%目标未实现，最终291203200–231仍封存。原正式A/B及所有候选/源数据/失败保留；大权重、原始RGB-D/HDF5/视频/缓存留本机，发布可复核数值、代码及实际更新回执。\n\n'
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
 p=PROJECT/name
 if summary.splitlines()[0] not in p.read_text():p.write_text(summary+p.read_text())
for p in [PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md',out/'README.md']:
 if summary.splitlines()[0] not in p.read_text():p.write_text((summary+p.read_text() if p.name=='README.md' else p.read_text()+'\n'+summary).rstrip()+'\n')
atomic_json(out/'center_closed_copy_receipts.json',receipts)
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json'];atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)));print(json.dumps(dict(copied=len(receipts),files=len(files),bytes=sum(x['bytes'] for x in files))))
