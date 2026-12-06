import gzip,json,shutil,time
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01';receipts=[]
def copy(p):
 dest=out/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);assert p.stat().st_size<16*2**20
 if p.suffix in ['.log','.jsonl']:
  dest=dest.with_suffix(dest.suffix+'.gz')
  with p.open('rb') as src,dest.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as dst:shutil.copyfileobj(src,dst)
 else:shutil.copy2(p,dest)
 receipts.append(dict(source=str(p),source_sha256=sha256(p),published=str(dest.relative_to(out)),published_sha256=sha256(dest)))
run=ROOT/'sensor_thread_gpu_gate01';assert read(run/'project_exit.json')['children_reaped'] and read(run/'result.json')['passed']
for p in run.rglob('*'):
 if p.is_file() and not p.is_symlink() and p.suffix in ['.json','.jsonl','.log','.py']:copy(p)
for name in ['sensor_thread_gpu_gate_installation.json','sensor_teacher_stream_cpu_gate.json','sensor_teacher_collection_decision.json']:copy(ROOT/name)
for name in ['sensor_teacher_collection_candidate_v3.py','check_sensor_teacher_stream_cpu.py','check_sensor_teacher_stream_cpu.log','prepare_sensor_teacher_collection.py','launch_sensor_teacher_collection.py','sensor_teacher_pool_candidate.py','audit_sensor_teacher_capture.py','publish_sensor_teacher_launch.py']:copy(ROOT/'staging'/name)
for p in (ROOT/'staging/sensor_thread_runtime').glob('*.py'):copy(p)
collection=ROOT/'sensor_teacher_round01_attempt01'
for name in ['registration.json','training_expansion_registry.json','transition.json']:copy(collection/name)
for child in collection.glob('collect_*_attempt*'):
 for name in ['session.json','plan.json','project_job_started.json','initialization.json']:
  p=child/name
  if p.exists():copy(p)
title='## 2026-12-04 质量门32开发闭合，实际传感条件教师采集启动'
summary=title+'\n\n质量门A旧8/新8为1/8、0/8，B为0/8、1/8；30合法完整、2碰撞拒绝、0技术未知，无启动重试。相对中心门A1/16对2/16、胜1负2；B1/16对3/16、胜1负3，不晋升。A持稳/近60mm/15mm/首子目标14/11/6/4，B13/9/5/3。两角色各60完整轮/9311实际更新，均9311正梯度、0零梯度，22422实际标签及22224门正值标签各60不同更新。学习owner并集12.505分钟，开发16.823分钟，全部回收，非GPU小时。A完整暖态循环p50/p95 177.82/272.57ms，B202.77/289.54ms。\n\n隔离CUDA线程调度门禁通过：595实际帧×双lane×A/B，逐拍完整命令、全部控制器状态及匹配缓存条件逐值相同。控制器墙钟A中位/P95串行59.23/141.77ms、并行55.79/139.32ms；B60.97/143.92→57.60/141.71ms，交替调用顺序。排除渲染/物理，当前仅约3.4ms中位改善；生产调度未安装，不称端到端加速或60Hz实时。owner已回收。\n\n依据闭合完整结果，11:45按登记训练291204140–147共8机会启动两路实际传感条件教师采集，构造错开，最多2owner。原冻结教师连续传感actor记忆、原生随机动作延迟/执行器/100mm布局保持；不是A/B自主结果。实际RGB-D/FK、actor、目标与达到q逐拍捕获，只有成功且传感/标签/权属核验通过的实际示范才可后续入池。失败与非法不重跑、不替换，原110训练/6验证和全部旧候选保持。尚无本批闭合或新学习；下一学习决定等待采集结果。\n\n暂存actor接口595帧真实历史CPU条件逐值一致；该检查不等于物理示范成功。首决策写入调用误用系统Python而缺h5py，未改科学状态；改用已核验venv后登记成功。\n\nA H24/K6、B真正H12/K3，DDIM16；仿真前端10/20Hz、反馈/动作60Hz、物理120Hz，不是墙钟实时。最终291203200–231仍封存，80–90%未实现；新基线取消。代码与轻量数值/全部实际更新回执发布大仓，大权重/HDF5/RGB-D/视频/缓存留本机。\n\n'
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
 p=PROJECT/name
 if title not in p.read_text():p.write_text(summary+p.read_text())
p=out/'README.md'
if title not in p.read_text():p.write_text(summary+p.read_text())
p=PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md'
if title not in p.read_text():p.write_text((p.read_text()+'\n'+summary).rstrip()+'\n')
atomic_json(out/'sensor_teacher_launch_copy_receipts.json',receipts)
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json'];atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)))
print(json.dumps(dict(receipts=len(receipts),files=len(files))))
