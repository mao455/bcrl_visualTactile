"""Publish complete center-gate outcomes and actual causal-history installation/launch."""
import gzip,json,shutil,time
from pathlib import Path
import numpy as np,h5py
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import export_evaluation
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01';audit=read(ROOT/'shadow_prefix_r04_audit_v1/summary.json');assert audit['complete'];receipts=[]
def copy(p,target=None):
 target=target or out/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);assert p.stat().st_size<16*2**20
 if p.suffix in ['.log','.jsonl']:
  target=target.with_suffix(target.suffix+'.gz')
  with p.open('rb') as src,target.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as dst:shutil.copyfileobj(src,dst)
 else:shutil.copy2(p,target)
 receipts.append(dict(source=str(p),source_sha256=sha256(p),published=str(target.relative_to(out)),published_sha256=sha256(target)))
for a in read(ROOT/'shadow_prefix_r04_eval_transition01.json')['attempts']:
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
for p in (ROOT/'shadow_prefix_r04_audit_v1').glob('*'):
 if p.is_file():copy(p)
for name in ['shadow_prefix_r04_online_geometry_audit.json','shadow_prefix_r04_eval_transition01.json','shadow_prefix_r04_learning_transition01.json','recurrent_local_r04_learning_decision.json','recurrent_local_installation.json','recurrent_local_r04_jobs_attempt01.json']:copy(ROOT/name)
for folder,destination in [('recurrent_local','staged_recurrent_local'),('recurrent_local_learning','staged_recurrent_local_learning'),('fresh_development16','staged_fresh_development16')]:
 for p in (ROOT/'staging'/folder).rglob('*'):
  if p.is_file() and p.suffix in ['.py','.json','.log']:copy(p,out/destination/p.relative_to(ROOT/'staging'/folder))
for name in ['install_recurrent_local.py','reserve_fresh_development16.py','publish_shadow_closed.py']:copy(ROOT/'staging'/name,out/'reproduction_scripts'/name)
for name in ['recurrent_local_regressions.log']:copy(ROOT/'staging'/name,out/'reproduction_logs'/name)
for role in 'AB':
 root=ROOT/f'recurrent_local_r04_{role}_e60_attempt01'
 for name in ['registration.json','session.json','matched_offline_planning.json','frozen_visual_io.json','nominal_reuse.json','local_feedback_gate.json']:
  if (root/name).exists():copy(root/name)
atomic_json(out/'recurrent_local_r04_learning_launch_snapshot.json',dict(snapshot_utc=time.time(),transition=read(ROOT/'recurrent_local_r04_learning_transition01.json'),scope='Actual launch snapshot, not proof of completed training'))
for p in (ROOT/'shadow_prefix_overlay_staged_v1').glob('*'):
 if p.is_file():copy(p)
for name in ['development_matrix_v1.json','development_matrix_v1.csv','development_matrix_v1.md']:copy(ROOT/name)
copy(ROOT/'fresh_development16_reservation.json')
summary='## 2026-12-04 建议监督32自主开发闭合，连续局部记忆学习启动\n\n'
for r in audit['cohorts']:summary+=f"{r['role']} {r['cohort']}严格{r['confirmed_success']}/8，合法{r['legal_complete']}、非法{r['illegal']}、技术未知{r['technical_unknown']}。"
summary+='共30合法完整、2碰撞拒绝、0未知、0启动重试。相对中心门，A1/16对2/16，胜1负2；B4/16对3/16，胜2负1、旧开发两个成功均保留，新开发更替。保守配对95%界A[-44.10,34.51]pp、B[-34.51,44.10]pp，未确立可靠晋升；保留B供新开发复核。\n\n'
for row in audit['summaries']:
 t=next(x for x in audit['timing'] if x['role']==row['role'] and x['phase']=='all')['observation_to_next_observation_s'];summary+=f"{row['role']}完整暖态循环p50/p95 {t['p50']*1000:.2f}/{t['p95']*1000:.2f}ms；"
summary+=f"评估owner并集{audit['owner_union_s']/60:.3f}分钟、全部回收，非GPU小时。30可观测初态15逐值同、30在1e-5内，不是隐藏状态反事实。A持稳/60mm/15mm/首子目标11/9/3/3，B12/11/9/6；主要缺口仍抓持和近孔控制。\n\n"
summary+='下一轮已按完整结果登记并启动：两角色用原110训练/6验证、仅22422实际执行专家标签，恢复中心门对照数据；新增可训练128GRU每拍读取52几何+87本体，输出接原197输入，原共同初始张量保持、新128列为零，前端与原后端全部冻结。固定60完整轮/9311更新、comparison_epoch_60.pt。没有建议overlay，目的是隔离连续历史架构对已闭合中心门的影响。A H24/K6、B真正H12/K3、DDIM16、原affine/估计器/执行器保持。\n\n'
summary+='原595/476真实历史CPU因果、逐拍/分块/双lane、缺帧、零门和初始输出通过；精确零初始化后循环参数从第三次临时更新有梯度。可训练循环状态随参数变化，显式拒绝冻结历史复用，使用原当前参数完整前缀重放与32tick梯度截断。安装在上轮owner全部回收后，61聚焦回归通过；CUDA实际595帧/4次临时学习/分块命令检查是本批训练前门禁，临时步排除正式年龄。此处尚无该变体正式完成或自主收益。\n\n'
summary+='另预留新16开发291204020–035，登记/plan/registry/reservation元数据排重通过，尚无模型选择/派发/物理。待当前对照闭合后冻结A/B各一候选及其完整父本，共64机会；不替换碰撞拒绝或重跑物理失败。原32终测291203200–231保持封存，新16仅开发。新基线继续取消，80–90%目标未实现。原正式A/B、所有候选/源数据/失败保留，轻量数值代码与更新回执发布大仓；原始RGB-D/HDF5/视频/权重/缓存留本机。\n\n'
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
 p=PROJECT/name
 if summary.splitlines()[0] not in p.read_text():p.write_text(summary+p.read_text())
for p in [PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md',out/'README.md']:
 if summary.splitlines()[0] not in p.read_text():p.write_text((summary+p.read_text() if p.name=='README.md' else p.read_text()+'\n'+summary).rstrip()+'\n')
atomic_json(out/'shadow_closed_copy_receipts.json',receipts)
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json'];atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)));print(json.dumps(dict(copied=len(receipts),files=len(files),bytes=sum(x['bytes'] for x in files))))
