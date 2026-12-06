"""Publish completed actual learning while autonomous development is still running."""
import gzip,json,shutil
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01';training=read(ROOT/'local_feedback_r04_training_complete.json');assert training['complete'];receipts=[]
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
for name in ['local_feedback_r04_training_complete.json','r04_common_nominal_audit.json','frozen_local_history_cpu_gate.json','local_feedback_r04_fit_cpu.json','local_feedback_r04_fit_transition.json']:copy(ROOT/name)
for p in (ROOT/'sensor_geometry_reinitialize_r04_v1').glob('*.json'):copy(p)
copy(ROOT/'frozen_history_cpu_window01/result.json')
for folder,destination in [('final_evaluation','staged_final_contract'),('rear_reinit','staged_rear_reinitialization'),('frozen_history','staged_frozen_history')]:
 for p in (ROOT/'staging'/folder).rglob('*'):
  if p.is_file() and p.suffix in ['.py','.json','.log']:copy(p,out/destination/p.relative_to(ROOT/'staging'/folder))
for name in ['prepare_reinitialize_r04_cache.py','audit_reinitialize_r04_cache.py','audit_local_feedback_r04_fit.py','audit_r04_online_geometry.py','advance_r04_fit_cpu.py','advance_r04_completed_audits.py','probe_frozen_local_history.py','probe_frozen_local_history_v2.py','publish_r04_closed.py','publish_r04_learning_complete.py','audit_r04_common_nominal.py']:
 copy(ROOT/'staging'/name,out/'reproduction_scripts'/name)
for name in ['frozen_local_history_cpu.log','frozen_local_history_cpu_v2.log','reinitialize_r04_cache.log','reinitialize_r04_accuracy.log','r04_training_complete_early.log','r04_fit_cpu.log','r04_common_nominal.log']:copy(ROOT/'staging'/name,out/'reproduction_logs'/name)
summary='''## 2026-12-04 R04两路学习真实完成，32开发机会运行中

北京时间04:19，两角色各60完整轮、9311实际更新闭合，固定comparison_epoch_60.pt；A SHA6962e2b034f24830540a6903483bb6b1dab00e57ec30c031b8546b08be122f12，B SHA539503037b38af99c7373bb91ee0dd04d58fa6521187b79bf440884ae4089a79。各22422合法tick恰60不同更新，10478门正值标签恰60；正梯度6967、零梯度2344，门资格不证明逐标签非零梯度。原前端与原后端全部逐值冻结，196共同role/source完整nominal所有张量一致。两训练owner已回收，并集30.676分钟，含缓存/加载门禁/验证/等待，非GPU小时。

A H24/K6、B真正H12/K3，DDIM16；各自旧8＋新8已打开开发共32自主机会已启动，两GPU owner、每owner两lane，构造错开。尚未完成自主评估，不报告本轮学习后的成功率；最终291203200–231仍封存。全116实际训练/验证历史的旧父本/原92局部头/新110局部头CPU拟合诊断完成，条件拟合与自主泛化分开，数据及更新数同时变化，不作等更新因果解释。

独立可选失锁重初始化116源缓存已完成，复用同源历史，仅4条需要新重建。训练门正值标签10478→10791；新18纠偏合法近60mm位置P95 68.648→0.591mm，原6验证不变；全程最大位置24.708mm/旋转96.575度保留。该变体未安装、无新物理或正式模型更新，当前110训练/开发仍用原估计器。

训练加速候选仅隔离暂存：冻结原后端的循环状态不随局部头更新变化。A/B实际4条不等长历史各1873帧、998合法标签、6个正式128tick窗口临时更新核验命令/损失/记忆/参数/优化器/更新回执逐值一致，CPU局部提速2.10/2.43倍，GPU与实际整轮提速尚未验证。此前单历史比较器因优化器整数字典键失败，原脚本/日志保留，修正版通过；临时更新全部丢弃，不计正式年龄。终测审计器另通过真实16开发记录和128机会含启动恢复/耗尽/中途失败/未派发的合成记账；0终测初态打开。

本次公开学习回执、冻结身份、拟合/几何诊断、待验证候选源码和失败记录；大权重、HDF5、RGB-D、视频、缓存留本机。80–90%仍是未达到的研究目标，继续以完整自主结果决定下一项工作。

'''
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
 p=PROJECT/name
 if summary.splitlines()[0] not in p.read_text():p.write_text(summary+p.read_text())
for p in [PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md',out/'README.md']:
 if summary.splitlines()[0] not in p.read_text():p.write_text((summary+p.read_text() if p.name=='README.md' else p.read_text()+'\n'+summary).rstrip()+'\n')
atomic_json(out/'r04_learning_complete_copy_receipts.json',receipts)
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json'];assert max(x['bytes'] for x in files)<16*2**20
atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)))
print(json.dumps(dict(copied=len(receipts),files=len(files),bytes=sum(x['bytes'] for x in files))))
