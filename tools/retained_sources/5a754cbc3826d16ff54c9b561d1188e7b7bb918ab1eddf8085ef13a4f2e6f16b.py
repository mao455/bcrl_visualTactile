"""Publish completed GPU gates and explicit production candidates with autonomous work pending."""
import gzip,json,shutil
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01';receipts=[]
def copy(p,target=None):
 target=target or out/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);assert p.stat().st_size<16*2**20
 if p.suffix in ['.log','.jsonl']:
  target=target.with_suffix(target.suffix+'.gz')
  with p.open('rb') as src,target.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as dst:shutil.copyfileobj(src,dst)
 else:shutil.copy2(p,target)
 receipts.append(dict(source=str(p),source_sha256=sha256(p),published=str(target.relative_to(out)),published_sha256=sha256(target)))
for name in ['rear_reinitialize_gate_r04_attempt01','rear_reinitialize_gate_r04_attempt02','frozen_history_gpu_window01']:
 root=ROOT/name;assert read(root/'project_exit.json')['children_reaped'] and read(root/'result.json')['passed']
 for p in sorted(root.rglob('*')):
  if p.is_file() and not p.is_symlink() and p.suffix in ['.json','.jsonl','.log']:copy(p)
for name in ['rear_reinitialize_r04_installation.json','frozen_history_production_installation.json','rear_reinitialize_r04_decision.json','rear_reinitialize_r04_evaluation_registration.json','local_feedback_r04_input_support.json']:copy(ROOT/name)
for folder,destination in [('rear_reinit','staged_rear_reinitialization'),('rear_reinit_learning','staged_rear_reinitialization_learning'),('frozen_history','staged_frozen_history')]:
 for p in (ROOT/'staging'/folder).rglob('*'):
  if p.is_file() and p.suffix in ['.py','.json','.log']:copy(p,out/destination/p.relative_to(ROOT/'staging'/folder))
for name in ['rear_reinitialize_installed_tests.log','rear_reinitialize_installed_tests_v2.log','rear_reinitialize_gate_r04.log','rear_reinitialize_gate_r04_attempt02.log','frozen_history_gpu_window01.log']:copy(ROOT/'staging'/name,out/'reproduction_logs'/name)
for name in ['audit_r04_local_input_support.py','publish_rear_reinitialize_running.py']:copy(ROOT/'staging'/name,out/'reproduction_scripts'/name)
for role in 'AB':
 root=ROOT/f'rear_reinitialize_r04_eval_{role}_attempt01'
 for name in ['session.json','plan.json']:copy(root/name)
summary='''## 2026-12-04 失锁重初始化完整GPU验收，32同权重开发对照启动

R04旧8/新8完整结果A3/8、0/8；B1/8、1/8，30合法、2动作前碰撞拒绝、0技术未知，全部owner已回收。开发中A最长stale284、B475，近60mm位置P95仍<0.7mm，不能把所有控制失败归因感知。新增同110训练/6验证的离线重初始化缓存已核验；正式旧A/B及全部中间pair保留。

重初始化可选运行时已在无科学owner时安装，lost≥5、间隔≥12、red≥40、当前CAD拟合RMSE<4mm/P90<6mm，仅当前允许传感。短236拍GPU检查通过但止于局部门开启前，命令差0；保留并另登记595拍实际训练历史×2lane×A/B检查，包含485拍后真正局部门影响。重复完整命令/记忆、未失锁对照及触发前均逐值同，条件与独立离线估计逐值同；改变lane命令最大差A0.066667/B0.063127rad。临时检查0正式更新、0物理，不是自主提升。

冻结循环状态复用GPU检查：每role4条真实不等长历史1873帧/998合法标签，6个原128tick窗口临时更新，命令/损失/记忆/参数/优化器/回执逐值一致；局部耗时A3.79倍、B2.93倍提速，排除缓存/验证，不外推整轮。显式training-only选项已安装，默认训练仍保持原路径；无后端核心学习时才允许复用，下一学习尚未启动。验证脚本首次缺tests路径导入失败，第二次unittest发现0项不计通过；改用pytest实际12项通过，全部尝试日志保留。

04:47同一R04完整权重仅改估计器的A/B各16自主机会已两路启动；旧8和新8分列、DDIM16、H24/K6与真正H12/K3及执行器保持。最多2owner/各2lane，构造错开，动作前300秒最多3次，物理失败不重跑，最终32封存。预计约15–25分钟完成此对照，非保证；再按完整结果决定匹配修复估计的60轮局部学习。

部署合同已支持将新训练绑定到同一重初始化估计器，原checkpoint默认估计保持；相关新训练脚本仍为待运行准备，不声称学习完成或自主收益。输入归一化探针A0/701、B2/1352局部门正值拍超过10，不支持优先盲目clip本体输入。大权重/HDF5/RGB-D/视频仍本机，发布真实回执/数值/源码。

'''
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
 p=PROJECT/name
 if summary.splitlines()[0] not in p.read_text():p.write_text(summary+p.read_text())
for p in [PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md',out/'README.md']:
 if summary.splitlines()[0] not in p.read_text():p.write_text((summary+p.read_text() if p.name=='README.md' else p.read_text()+'\n'+summary).rstrip()+'\n')
atomic_json(out/'rear_reinitialize_running_copy_receipts.json',receipts)
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json'];atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)))
print(json.dumps(dict(copied=len(receipts),files=len(files),bytes=sum(x['bytes'] for x in files))))
