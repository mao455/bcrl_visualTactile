import json,shutil,gzip,time
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01'
for name in ['front_geometry_eta.json','front_geometry_control_matching_live.json','front_geometry_exposure_live.json','graph_audit_v2/first_plan_pairs.json']:
 p=ROOT/name;dest=out/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
for name in ['status_front_geometry.py','prepare_front_geometry_eval.py','advance_front_geometry_eval.py','audit_front_geometry_eval.py','audit_front_geometry_exposure.py','audit_front_geometry_rear.py','audit_front_geometry_training.py','benchmark_sensor_threads.py','publish_running_geometry.py']:
 shutil.copy2(ROOT/'staging'/name,out/'reproduction_scripts'/name)
for p in (ROOT/'frontend_sensor_thread_benchmark01').glob('*.json'):
 dest=out/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
for role in 'AB':
 root=ROOT/f'front_geometry_{role}_e60_attempt01'
 for name in ['project_job_started.json','project_status.json',f'{role}/training/configuration.json',f'{role}/training/frontend_sensor_initialization.json']:
  p=root/name;dest=out/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
summary='''## 2026-12-03 20:47前端几何A/B并行学习启动

两条正式链均从原登记父本重新初始化，A H24/K6、B H12/K3，各前端60轮→新SHA匹配缓存→后端60轮；一次性gate更新不计入。持续检查已证实正式EMA几何分支非零、同对照数据/归一化/采样deck一致。21:12读数B完成32轮、A26轮，未完结；依据当前epoch吞吐加前轮同数据缓存/后端尾段，估计完整学习22:15–22:45完成，不含自主开发/独立终测，不是保证。两GPU owner之外未启动额外GPU科学作业。

graph对照补充限制：16组初始采样RNG一致，但首个实际计划均不逐值相同，最大0.01632887rad；仅14组数值初态逐值相同。没有记录到足以隔离原因的同条件在线重放，不能把后续成功差归因graph，离线同条件门禁也不证明在线输入相同。结果保持A0/8、B1/8，无端到端加速证据，未晋升。

已有两训练历史各120帧CPU估计并行探针，2lane按serial/parallel/parallel/serial次序、排除前12拍，全部条件与原缓存逐值相同。prepared-packet估计p50/p95为串行54.64/65.92ms、线程并行41.08/52.09ms；与两训练owner同时运行，排除HDF5转换/策略/GPU/物理渲染。仅潜在局部优化，未改变活动worker或部署调度，未称完整循环提速。终测仍未打开，本轮继续。

'''
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
 p=PROJECT/name;p.write_text(summary+p.read_text())
p=PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md';p.write_text(p.read_text().rstrip()+'\n\n'+summary.rstrip()+'\n')
p=out/'README.md';p.write_text(summary+p.read_text())
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json']
assert len(files)==len({x['path'] for x in files})
atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)))
print(json.dumps(dict(files=len(files),bytes=sum(x['bytes'] for x in files))))
