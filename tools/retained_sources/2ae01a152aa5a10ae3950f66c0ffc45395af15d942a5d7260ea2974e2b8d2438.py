"""Publish offline sensor evidence; active learning/controller sources stay frozen."""
import json,shutil,gzip,time
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01'
for name in ['sensor_geometry_accuracy.json','sensor_geometry_reinitialize_accuracy.json']:
 shutil.copy2(ROOT/name,out/name)
for directory in ['sensor_reinitialize_pilot01','sensor_geometry_reinitialize_v1','staging/reinit_integration']:
 for p in sorted((ROOT/directory).rglob('*')):
  if not p.is_file() or p.is_symlink() or p.suffix not in ('.json','.py','.patch'):continue
  dest=out/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
for name in ['audit_geometry_accuracy.py','audit_reinitialized_accuracy.py','score_sensor_reinitialize.py','probe_sensor_reinitialize.py','prepare_reinitialized_cache.py','sensor_reinitialize_candidate.py','prepare_sensor_reinit_integration.py','check_staged_reinitialize.py','publish_reinitialization.py']:
 shutil.copy2(ROOT/'staging'/name,out/'reproduction_scripts'/name)
summary='''## 2026-12-03 传感失锁离线修复候选，未进入活动训练或自主控制

84源估计评分发现两旧训练历史长时间lost：layout10_train_28817028与r05_A_layout10_train_28817025_phase_transport，近60mm估计位置P95为163.42/161.75mm、最大stale158/237拍。新增6纠偏近60mmP95仅0.652mm。真值仅离线评分，未输入tracker/学生，不能将整体失败统一归为这两条历史。

独立候选在lost且stale≥5、有≥40红色深度点时，仅用当前传感点做CAD重初始化，至少间隔12拍，接受RMSE<4mm且P90<6mm。两坏例各一次恢复，近60mmP95降至0.700/0.661mm；两训练对照同步保留。84源独立缓存中72条原轨迹因全程stale<5而精确复用，12条触发历史（3已在pilot、9新重建）均登记一次接受；78训练/6验证及所有标签保持。冻结原78训练估计几何归一化，未用验证统计。近60mm全部训练7616帧位置P95为0.661mm、最大0.754mm；验证563帧保持P95 0.685mm。它们是固定历史上的离线估计结果，不是新自主成功率。

隔离代码验收对两坏例和一新纠偏共1458帧通过：实际packet入口的52条件与缓存逐值一致，episode重置一致，未登记阈值拒绝；CPU-only、0新物理/0优化器更新。代码仅暂存在staging/reinit_integration，活动A/B60轮训练、缓存和控制器均未热改。重初始化有约0.5s尾延迟风险，尚未给出实际控制周期下触发时延。后续采用取决于当前完整自主结果和独立部署验证；最终32仍未打开。

'''
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
 p=PROJECT/name;p.write_text(summary+p.read_text())
p=PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md';p.write_text(p.read_text().rstrip()+'\n\n'+summary.rstrip()+'\n')
p=out/'README.md';p.write_text(summary+p.read_text())
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json']
assert len(files)==len({x['path'] for x in files})
atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)))
print(json.dumps(dict(files=len(files),bytes=sum(x['bytes'] for x in files))))
