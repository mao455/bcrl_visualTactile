"""Publish only light snapshots and exact staged sources; no large local payloads."""
import gzip,hashlib,json
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01';parent=ROOT/'sensor_takeover01_attempt01';copies=[]
def copy(path):
 data=path.read_bytes();assert len(data)<16*2**20
 target=out/path.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True)
 if path.suffix=='.log':target=target.with_suffix('.log.gz');target.write_bytes(gzip.compress(data,mtime=0))
 else:target.write_bytes(data)
 copies.append(dict(source=str(path),snapshot_source_sha256=hashlib.sha256(data).hexdigest(),published=str(target.relative_to(out)),published_sha256=sha256(target)))
for name in ['sensor_takeover01_decision.json','sensor_takeover01_first_actual_capture_gate.json','sensor_teacher01_alignment_screen_replay.json']:
 p=ROOT/name
 if p.exists():copy(p)
for p in sorted((ROOT/'staging/sensor_takeover01').rglob('*')):
 if p.is_file() and p.suffix in ['.py','.log']:copy(p)
for name in ['sensor_teacher_takeover_candidate_v1.py','sensor_teacher_takeover_candidate_v2.py','commit_sensor_teacher01_closed.py','commit_sensor_teacher01_closed_v2.py','sensor_teacher01_closed_commit.log','sensor_teacher01_closed_commit_v2.log']:
 copy(ROOT/'staging'/name)
for name in ['registration.json','jobs.json','training_expansion_registry.json','inherited_actor_gate.json','tight_project_before_install.py','transition.json']:
 copy(parent/name)
for child in sorted(parent.glob('collect_*_attempt*')):
 for name in ['plan.json','session.json','project_job_started.json','project_exit.json','startup_timeout_decision.json']:
  p=child/name
  if p.exists():copy(p)
title='## 2026-12-04 118池自主开发闭合，实际传感教师纠偏16机会启动'
summary=title+'\n\nA旧8/新8严格1/8、1/8，B为1/8、0/8；共30合法完整、2碰撞拒绝、0技术未知。A对110池中心门2/16总数持平、胜2负2；B1/16对3/16、胜0负2，不晋升。主要近60mm未入15mm失败A5/B6，抓持前失败A2/B3。暖态完整循环p50/p95 A141.17/268.93ms、B168.42/267.02ms；开发owner并集20.550分钟，含B一次动作前构造超时/等待，非GPU小时，全部回收。并发时段不同，不将墙钟差宣称单项优化提速。\n\n依据完整结果，12:34登记并启动8个既有训练family291204140–147×完整A/B共16次真实纠偏机会。使用本轮118池固定末轮学生做数据采集，未宣称最佳或晋升；原冻结1024LSTM教师从tick0读取实际RGB-D/FK、本体及前拍执行目标，原生随机延迟与执行器保持。仅既有持稳12拍、未入15mm、root≤90mm、36拍停滞及两次确认后执行；无固定时刻兜底。只读开发重放覆盖14失败及2成功历史，触发不证明错误或可救。\n\n两owner/每owner一个串行lane，构造错开；CPU物理/standard相机与原评估配置相同，但序列runner与queued评估不同，不称隐藏状态等价。A H24/K6、B真正H12/K3、DDIM16，前端仿真10/20Hz、反馈/动作60Hz、物理120Hz。新重访registry绑定当前118来源，原6验证与最终291203200–231隔离；学生前缀/队列冲洗mask0，仅核验通过的成功实际后缀才可入池，失败/非法不替换。此处尚无整批闭合或新增学习。\n\n首回归6项旧夹具使用3维假actor，与现行140维合同不符；保留失败日志，修正夹具并加入显式传感输入路由覆盖后70项通过，未放宽运行接口。已有传感actor类与8条实采成功示范版本AST一致；新接管仍逐条实际审计。源码安装时无本项目科学owner，运行中不热改。\n\n估计本批采集20–40分钟；若获得准入标签，同结构两路完整学习约15–25分钟、后续32自主开发约15–25分钟，新缓存和等待另计，以实测更新。80–90%未实现，新基线继续取消，最终32仍封存。正式A/B、全部候选/数据/失败保持；上传代码与轻量数值，原始RGB-D/HDF5/视频/权重/缓存留本机。\n\n'
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
 p=PROJECT/name
 if title not in p.read_text():p.write_text(summary+p.read_text())
p=out/'README.md'
if title not in p.read_text():p.write_text(summary+p.read_text())
p=PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md'
if title not in p.read_text():p.write_text(p.read_text().rstrip()+'\n\n'+summary.rstrip()+'\n')
atomic_json(out/'sensor_takeover01_start_copy_receipts.json',copies)
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p!=out/'manifest.json'];atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(r['bytes'] for r in files)))
print(json.dumps(dict(published=len(copies),manifest_files=len(files))))
