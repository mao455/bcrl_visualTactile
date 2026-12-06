"""Publish the registered local feedback learner and its real pre-training checks."""
import json,shutil
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01';stage=ROOT/'staging/local_feedback';receipts=[]
def copy(p,target=None):
 target=target or out/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);assert p.stat().st_size<16*2**20
 shutil.copy2(p,target);receipts.append(dict(source=str(p),source_sha256=sha256(p),published=str(target.relative_to(out)),published_sha256=sha256(target)))
for role in 'AB':
 root=ROOT/f'local_feedback_{role}_e60_attempt01';assert (root/'project_job_started.json').exists()
 for name in ['registration.json','session.json','project_job_started.json','local_configuration_ready.json','matched_offline_planning.json']:
  copy(root/name)
for name in ['cpu_gate.json','installation_bindings.json','installed.json','gate_cpu.py','install.py']:
 copy(stage/name,out/'local_feedback_implementation'/name)
for name in ['prepare_local_feedback.py','publish_local_running.py']:copy(ROOT/'staging'/name,out/'reproduction_scripts'/name)
summary='''## 2026-12-04 局部反馈学习已登记并行启动

前轮32完整自主闭合：新92池A1/8、B2/8；旧87池等1979更新A0/8、B2/8。A胜1负0，B胜1负1，未建立可靠收益。全部合法、最终技术未知0；两次动作前启动超时保留，6worker全回收，owner并集26.346分钟非GPU小时。原87池前120拍条件拟合没有普遍退化，不能把闭环早期失败统一归为遗忘。

下一候选从既有完整A匹配H24/K6（开发2/8）和B真正H12/K3（开发3/8）出发，前端与原后端全部冻结。新增197→256→256→29局部反馈头，输入当前传感52、当前本体前87项、当前nominal29与原后端raw29；用真实92训练/6验证及原动作归一化，原FY目标、执行器与DDIM16保持。条件门仅用估计关键点对估计当前目标的距离：≤60mm全开、≥80mm为零、中间线性；lost或stale>4拍为零。它不读取原生阶段/成功或专家，不放宽任务。该距离不冒称原生评分距离。

既有传感反馈嵌入新增后恒为零并冻结，仅训练局部头。16聚焦检查通过；A/B各296帧真实旧历史CPU加载、初始完整raw/记忆、两次临时学习后零门区raw/全部记忆保持、未来帧干预和新载荷重载通过。临时2步不计正式学习；GPU实际新后缀门禁属于流水后续阶段，尚不声称通过。

前轮owner全部回收后才安装，当前两学习owner02:29并行启动各自新SHA/H/K的98源匹配缓存→真实CUDA门禁→固定60完整轮局部学习，部署comparison_epoch_60.pt。全部旧参数冻结；零门标签不能算作局部头有效曝光，将另审计门正值标签的逐tick更新。新数据与局部架构同时变化，不作纯架构因果结论。尚未完成本候选学习或自主评估，80–90%仍未实现；最终291203200–231未打开。\n\n'''
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
 p=PROJECT/name
 if summary.splitlines()[0] not in p.read_text():p.write_text(summary+p.read_text())
for p in [PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md',out/'README.md']:
 if summary.splitlines()[0] not in p.read_text():p.write_text((summary+p.read_text() if p.name=='README.md' else p.read_text()+'\n'+summary).rstrip()+'\n')
atomic_json(out/'local_running_copy_receipts.json',receipts)
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json']
assert max(x['bytes'] for x in files)<16*2**20
atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)))
print(json.dumps(dict(copied=len(receipts),files=len(files),bytes=sum(x['bytes'] for x in files))))
