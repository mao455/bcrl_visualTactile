"""Publish closed formal learners and explicitly pending autonomous evaluation."""
import gzip,json,shutil,time
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01';training=read(ROOT/'reinitialized_local_r04_training_complete.json');assert training['complete'];receipts=[]
def copy(p,target=None):
 target=target or out/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);assert p.stat().st_size<16*2**20
 if p.suffix in ['.log','.jsonl']:
  target=target.with_suffix(target.suffix+'.gz')
  with p.open('rb') as src,target.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as dst:shutil.copyfileobj(src,dst)
 else:shutil.copy2(p,target)
 receipts.append(dict(source=str(p),source_sha256=sha256(p),published=str(target.relative_to(out)),published_sha256=sha256(target)))
for role in 'AB':
 root=ROOT/f'reinitialized_local_r04_{role}_e60_attempt03';assert read(root/'project_exit.json')['children_reaped']
 for p in sorted(root.rglob('*')):
  if p.is_file() and not p.is_symlink() and p.suffix in ['.json','.jsonl','.log','.png']:copy(p)
 copy(ROOT/f'reinitialized_local_r04_{role}_final_audit.json')
for name in ['reinitialized_local_r04_training_complete.json','reinitialized_local_r04_fit_cpu.json','geometry_input_support_v1.json','center_gate_candidate_audit_v1.json','center_gate_region_audit_v1.json']:
 p=ROOT/name
 if p.exists():copy(p)
for folder,destination in [('center_gate','staged_center_gate'),('center_gate_learning','staged_center_gate_learning')]:
 for p in (ROOT/'staging'/folder).glob('*'):
  if p.is_file() and p.suffix in ['.py','.json','.log']:copy(p,out/destination/p.name)
for name in ['audit_geometry_input_support.py','audit_center_gate_candidate.py','audit_center_gate_regions.py','audit_reinitialized_local_r04_fit.py','advance_reinitialized_fit_cpu.py','publish_reinitialized_learning.py']:copy(ROOT/'staging'/name,out/'reproduction_scripts'/name)
for name in ['geometry_input_support_v1.log','center_gate_candidate_audit_v1.log','center_gate_region_audit_v1.log','reinitialized_local_r04_training_complete.log']:copy(ROOT/'staging'/name,out/'reproduction_logs'/name)
atomic_json(out/'reinitialized_local_r04_evaluation_launch_snapshot.json',dict(snapshot_utc=time.time(),transition=read(ROOT/'reinitialized_local_r04_eval_transition03.json'),scope='Actual mutable evaluation status captured; not a completed outcome'))
summary='## 2026-12-04 匹配估计60轮学习完成，32自主开发接续\n\n'
for r in training['rows']:
 summary+=f"{r['role']}固定60完整轮/9311更新，正梯度{r['positive_gradient_optimizer_updates']}、零梯度{r['zero_gradient_optimizer_updates']}；22422合法tick及10791门正值tick各60不同更新，原前端/原后端所有张量冻结，末轮SHA{r['backend_sha256']}。"
summary+=f"两训练owner已回收，第三次启动至回收认证并集{training['owner_union_s']/60:.3f}分钟；前一同110池流水30.676分钟。本次同时复用完整nominal与冻结循环历史，且传感估计输入变化，不把整轮差值归为单项优化的隔离测速；非GPU小时。前两次准备失败0正式更新原样保留。\n\n"
summary+='05:21已接续两角色各16完整自主开发，最大2GPU owner、构造错开，预计05:40–05:50闭合，未完成前不报告该候选成功率。DDIM16、A H24/K6、B真正H12/K3、原动作/归一化保持，部署估计器与训练修复缓存绑定；独立最终32仍封存，80–90%目标未实现。\n\n'
summary+='只读输入诊断：10791门正值训练拍、此前两组开发全部局部正门拍，几何归一化clip10计数均0，不支持优先改归一化。另暂存中心距离门候选，未安装/训练/物理：同110训练新增4975有实际专家标签的拍（旧92中4195、新18中780），覆盖较大角度；两组已有开发新增拍多数在回溯持稳后，6例会提前2–18拍，不能称不会改变抓持。当前595拍实际A/B CPU检查仅证明默认路径/零初始输出/记忆/远区与执行界保持，GPU正式门禁及闭环仍未执行。等当前完整结果决定是否试验。\n\n'
summary+='正式原A/B和所有中间pair/数据/失败保留。源码与轻量数值/全部更新回执发布大仓既有分支；原始传感、HDF5、视频、大权重及缓存留本机。\n\n'
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
 p=PROJECT/name
 if summary.splitlines()[0] not in p.read_text():p.write_text(summary+p.read_text())
for p in [PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md',out/'README.md']:
 if summary.splitlines()[0] not in p.read_text():p.write_text((summary+p.read_text() if p.name=='README.md' else p.read_text()+'\n'+summary).rstrip()+'\n')
atomic_json(out/'reinitialized_local_r04_learning_copy_receipts.json',receipts)
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json'];atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)));print(json.dumps(dict(copied=len(receipts),files=len(files),bytes=sum(x['bytes'] for x in files))))
