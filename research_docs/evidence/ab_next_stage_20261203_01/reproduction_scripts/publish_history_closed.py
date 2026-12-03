"""Publish complete center-gate outcomes and actual causal-history installation/launch."""
import gzip,json,shutil,time
from pathlib import Path
import numpy as np,h5py
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import export_evaluation
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01';audit=read(ROOT/'history_local_r04_audit_v1/summary.json');assert audit['complete'];receipts=[]
def copy(p,target=None):
 target=target or out/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);assert p.stat().st_size<16*2**20
 if p.suffix in ['.log','.jsonl']:
  target=target.with_suffix(target.suffix+'.gz')
  with p.open('rb') as src,target.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as dst:shutil.copyfileobj(src,dst)
 else:shutil.copy2(p,target)
 receipts.append(dict(source=str(p),source_sha256=sha256(p),published=str(target.relative_to(out)),published_sha256=sha256(target)))
for a in read(ROOT/'history_local_r04_eval_transition01.json')['attempts']:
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
for p in (ROOT/'history_local_r04_audit_v1').glob('*'):
 if p.is_file():copy(p)
for name in ['history_local_r04_online_geometry_audit.json','history_local_r04_eval_transition01.json','history_local_r04_learning_transition01.json','shadow_prefix_r04_learning_decision.json','shadow_prefix_installation.json','shadow_prefix_r04_jobs_attempt01.json']:copy(ROOT/name)
for folder,destination in [('shadow_supervision','staged_shadow_supervision'),('shadow_prefix_learning','staged_shadow_prefix_learning')]:
 for p in (ROOT/'staging'/folder).rglob('*'):
  if p.is_file() and p.suffix in ['.py','.json','.log']:copy(p,out/destination/p.relative_to(ROOT/'staging'/folder))
for name in ['install_shadow_prefix.py','publish_history_closed.py']:copy(ROOT/'staging'/name,out/'reproduction_scripts'/name)
for name in ['shadow_prefix_regressions.log']:copy(ROOT/'staging'/name,out/'reproduction_logs'/name)
for role in 'AB':
 root=ROOT/f'shadow_prefix_r04_{role}_u9311_attempt01'
 for name in ['registration.json','session.json','matched_offline_planning.json','frozen_visual_io.json','nominal_reuse.json','local_feedback_gate.json']:
  if (root/name).exists():copy(root/name)
atomic_json(out/'shadow_prefix_r04_learning_launch_snapshot.json',dict(snapshot_utc=time.time(),transition=read(ROOT/'shadow_prefix_r04_learning_transition01.json'),scope='Actual launch snapshot, not proof of completed training'))
for p in (ROOT/'shadow_prefix_overlay_staged_v1').glob('*'):
 if p.is_file():copy(p)
for name in ['development_matrix_v1.json','development_matrix_v1.csv','development_matrix_v1.md']:copy(ROOT/name)
summary='## 2026-12-04 短历史32自主开发闭合，等更新建议监督启动\n\n'
for r in audit['cohorts']:summary+=f"{r['role']} {r['cohort']}严格{r['confirmed_success']}/8，合法{r['legal_complete']}、非法{r['illegal']}、技术未知{r['technical_unknown']}。"
summary+='共30合法完整、2碰撞拒绝、0未知、0启动重试。A相对中心门同2/16，胜1负1；B2/16对3/16，胜1负2。小样本未支持短历史可靠收益，不晋升；所有owner已回收。\n\n'
for row in audit['summaries']:
 t=next(x for x in audit['timing'] if x['role']==row['role'] and x['phase']=='all')['observation_to_next_observation_s'];summary+=f"{row['role']}完整暖态循环p50/p95 {t['p50']*1000:.2f}/{t['p95']*1000:.2f}ms；"
summary+=f"评估owner并集{audit['owner_union_s']/60:.3f}分钟，含等待非GPU小时。A持稳/60mm/15mm/首子目标13/10/5/5，B12/11/7/6；过首子目标后仍失败A3/B4。近60mm位置P95均<0.68mm，全程仍有419–482mm位置跳变、旋转近180度及最长陈旧12拍，不能用近段统计否认失锁。\n\n"
summary+='依据完整结果，两角色均保留较简单当前几何中心门局部头作为下一对照架构，既有中心门9311更新模型为参照。下一轮已按统一入口双路启动：仍110训练/6验证、同原冻结完整父本、同初始参数/affine/nominal/修复估计/动作/DDIM16，新增1360个真实学生访问前缀上的记录教师建议，只监督后端；原22422执行专家标签保持。建议来自18条训练源、未执行，不称实际纠偏或专家救回。全18教师循环流与原生映射已实际CPU重放核验，部署仍零专家/零真值决策。\n\n'
summary+='训练固定与参照相同9311更新，于epoch59/完整group32停止，保留last.pt；原参照60轮，新增建议变体各标签58–59次曝光，不能称等曝光。总监督23782、门正值17126；实际执行与未执行建议分别审计。原源/nominal载荷不写入，显式带SHA的训练overlay只改变目标与mask，6验证及所有观测/原执行权属保持。61聚焦回归通过，真实CUDA加载/两临时步/建议mask与缓存门禁是正式学习前阶段，临时更新排除年龄。安装前确认上轮全部回收，无热改。\n\n'
summary+='按近期吞吐预计本次双路完整学习15–25分钟，完整32自主开发另15–25分钟，后续实际进度优先；尚无该变体自主结果。80–90%目标未实现，最终291203200–231仍封存。正式原A/B、候选、源数据和所有失败保持；代码、轻量数值与训练回执发布大仓，原始RGB-D/HDF5/视频/权重/缓存留本机。\n\n'
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
 p=PROJECT/name
 if summary.splitlines()[0] not in p.read_text():p.write_text(summary+p.read_text())
for p in [PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md',out/'README.md']:
 if summary.splitlines()[0] not in p.read_text():p.write_text((summary+p.read_text() if p.name=='README.md' else p.read_text()+'\n'+summary).rstrip()+'\n')
atomic_json(out/'history_closed_copy_receipts.json',receipts)
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json'];atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)));print(json.dumps(dict(copied=len(receipts),files=len(files),bytes=sum(x['bytes'] for x in files))))
