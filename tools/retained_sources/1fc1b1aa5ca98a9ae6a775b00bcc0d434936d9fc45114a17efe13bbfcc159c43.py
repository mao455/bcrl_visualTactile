"""Publish completed center-gate learning, pending autonomy and bounded CPU probes."""
import gzip,json,shutil,time
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01';training=read(ROOT/'center_local_r04_training_complete.json');assert training['complete'];receipts=[]
def copy(p,target=None):
 target=target or out/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);assert p.stat().st_size<16*2**20
 if p.suffix in ['.log','.jsonl']:
  target=target.with_suffix(target.suffix+'.gz')
  with p.open('rb') as src,target.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as dst:shutil.copyfileobj(src,dst)
 else:shutil.copy2(p,target)
 receipts.append(dict(source=str(p),source_sha256=sha256(p),published=str(target.relative_to(out)),published_sha256=sha256(target)))
for role in 'AB':
 root=ROOT/f'center_local_r04_{role}_e60_attempt01';assert read(root/'project_exit.json')['children_reaped']
 for p in sorted(root.rglob('*')):
  if p.is_file() and not p.is_symlink() and p.suffix in ['.json','.jsonl','.log','.png']:copy(p)
 copy(ROOT/f'center_local_r04_{role}_final_audit.json')
for name in ['center_local_r04_training_complete.json','center_local_r04_fit_cpu.json','center_local_r04_fit_transition.json','expert_temporal_dependence_registration.json','expert_temporal_dependence_v1.json','geometry_history_probe_v1.json']:copy(ROOT/name)
for folder,destination in [('history_local','staged_history_local'),('history_local_learning','staged_history_local_learning')]:
 for p in (ROOT/'staging'/folder).rglob('*'):
  if p.is_file() and p.suffix in ['.py','.json','.log']:copy(p,out/destination/p.relative_to(ROOT/'staging'/folder))
for name in ['audit_center_local_r04_fit.py','advance_center_fit_cpu.py','audit_expert_temporal_dependence.py','probe_geometry_history.py','publish_center_learning.py']:copy(ROOT/'staging'/name,out/'reproduction_scripts'/name)
for name in ['center_local_r04_training_complete.log','center_local_r04_fit_cpu.log','expert_temporal_dependence_v1.log','geometry_history_probe_v1.log']:copy(ROOT/'staging'/name,out/'reproduction_logs'/name)
atomic_json(out/'center_local_r04_evaluation_launch_snapshot.json',dict(snapshot_utc=time.time(),transition=read(ROOT/'center_local_r04_eval_transition01.json'),scope='Actual mutable evaluation status captured; not completed outcomes'))
summary='## 2026-12-04 中心距离门60轮学习完成，32自主开发进行中\n\n'
for r in training['rows']:
 summary+=f"{r['role']}固定60完整轮/9311更新，正梯度{r['positive_gradient_optimizer_updates']}、零梯度{r['zero_gradient_optimizer_updates']}；22422合法tick及15766门正值tick各60不同更新，原前端/原后端全部冻结，末轮SHA{r['backend_sha256']}。"
summary+=f"两训练owner已回收，认证并集{training['owner_union_s']/60:.3f}分钟，含门禁/验证/等待，非GPU小时。05:52两角色各16自主开发已接续，预计06:10–06:20闭合；此时不报告新成功率。A H24/K6、B真正H12/K3、DDIM16、原执行器保持，最终32封存。\n\n"
summary+='完整116历史CPU条件拟合：中心门新增的780个R04合法标签上，A臂/手MSE由9.602e-7/4.472e-4降至4.290e-7/2.150e-4 rad²；B由1.070e-6/5.322e-4降至4.751e-7/2.364e-4。对应旧关键点门在这些拍恒为零；这是相同记录输入的拟合改善，不能冒充自主收益。全116历史远区零门命令保持。\n\n'
summary+='4条预先按身份排序选取的真实训练历史、1965拍专家CPU完整重放对实际raw最大误差<7.2e-6，首150拍原生映射检查通过；清空LSTM会显著改动作，仅支持专家依赖历史，不证明学生需要相同网络。另4次固定ridge线性诊断拟合（非策略更新），同110训练/6验证、同15766/967合法门正值拍，加入真实过去1/6/12拍几何后验证臂/手MSE约下降3–4%，没有选择超参或读取终测。\n\n'
summary+='短历史局部头仅暂存：197当前输入加3×(52几何+存在标志)=356，过去1/6/12拍对应16.7/100/200ms；新输入列零初始化，其余共同初始化保持。固定12拍缓冲无可训练循环参数，原core记忆仍冻结；训练nominal与归一化可严格复用。595/476两条真实不等长历史×A/B的CPU因果、缺帧mask、逐拍/整块及双lane状态核验通过，raw差<3.4e-6，未声称逐值算术相同。首暂存文本替换漏插历史方法，在CPU前向前失败并保留；修正版通过。未安装该变体、未完成GPU门禁或正式学习，等中心门完整自主结果决定。\n\n'
summary+='80–90%目标仍未实现。正式A/B及所有候选/源数据/失败保留；大权重、RGB-D、HDF5、视频与缓存留本机，公开代码、轻量数值和完整实际更新回执。\n\n'
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
 p=PROJECT/name
 if summary.splitlines()[0] not in p.read_text():p.write_text(summary+p.read_text())
for p in [PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md',out/'README.md']:
 if summary.splitlines()[0] not in p.read_text():p.write_text((summary+p.read_text() if p.name=='README.md' else p.read_text()+'\n'+summary).rstrip()+'\n')
atomic_json(out/'center_learning_copy_receipts.json',receipts)
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json'];atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)));print(json.dumps(dict(copied=len(receipts),files=len(files),bytes=sum(x['bytes'] for x in files))))
