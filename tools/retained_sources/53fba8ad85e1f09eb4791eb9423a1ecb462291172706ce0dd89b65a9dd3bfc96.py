import gzip,json,shutil,time
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import export_evaluation
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01'
for name in ['sensor_reuse_cuda_gate_attempt01','sensor_reuse_cuda_gate_attempt02']:
 root=ROOT/name;assert read(root/'project_exit.json')['children_reaped']
 export_evaluation(root,out/name)
 for p in root.glob('*.py'):
  target=out/name/p.name;shutil.copy2(p,target)
assert read(ROOT/'sensor_reuse_cuda_gate_attempt02/result.json')['passed']
for name in ['sensor_reuse_installation.json','dual_closure_transition.json','correction_round02_selection.json']:
 shutil.copy2(ROOT/name,out/name)
for name in ['audit_dual_online_geometry_attempt01.py','install_sensor_reuse_gate.py','advance_dual_closure.py','prepare_r02_collection.py','startup_guard_collection.py','publish_dual_reuse.py']:
 shutil.copy2(ROOT/'staging'/name,out/'reproduction_scripts'/name)
parent=ROOT/'correction_round02_attempt01'
for p in [parent/'registration.json',parent/'training_expansion_registry.json']:
 dest=out/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
for role in 'AB':
 old=parent/f'collect_{role}_attempt01';assert read(old/'project_exit.json')['children_reaped'];export_evaluation(old,out/old.relative_to(ROOT))
 active=parent/f'collect_{role}_attempt02'
 for name in ['plan.json','session.json']:
  dest=out/(active/name).relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(active/name,dest)
summary='''## 2026-12-03 同拍几何复用GPU验收，第二轮纠偏已登记

双几何固定末轮完整自主A/B各2/8，16合法完整、最终未知0；A一次动作前300秒启动超时重试保留。较同前端无后端几何对照各胜1负0、保留1成功，仅已打开开发小样本，不晋升为80–90%达标。完整循环p50/p95 A177.35/271.76ms、B180.05/264.81ms。A005传感失锁最长482拍，近60mm的13拍位置误差中位162.23mm/最大170.33mm；整体近孔P95不能掩盖这个失败。B近60mmP95 0.625mm、最大0.744mm，不把全部失败统一归因感知。

前后端实际条件/位姿/阶段和非计时质量逐拍相同；初审错误要求两次独立fit_s计时相同而失败，原脚本/回执保留，修正仅排除墙钟计时字段。显式同拍复用减少第二次估计，真实GPU完整控制器各2条25帧历史命令/记忆/计划/随机流逐值相同。暖机局部控制器中位A124.46→72.70ms、B123.82→79.25ms，非物理完整循环或自主收益。首门禁缺离线depth_m字段在动作前失败，独立attempt02修复并通过，两owner已回收。

新训练291203108–115共16纠偏机会已登记，选本次双几何完整pair用于研究纠偏而非最终晋升；此前B无几何H12曾3/8，不能称当前2/8为总体最佳。4family用既有全阶段0退步屏幕、4family用既有35mm持握对准屏幕，无固定时刻回退。首次两个worker因source_root仍指旧池、SHA绑定当前78池而在run_started前失败；新attempt02仅修正源路径和资源session，所有历史/失败保留。新的采集和学习尚未闭合，专家救回不得计自主成功。最终32仍封存，正式旧A/B保持，本轮继续。

'''
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
 p=PROJECT/name
 if summary.splitlines()[0] not in p.read_text():p.write_text(summary+p.read_text())
for p in [PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md',out/'README.md']:
 if summary.splitlines()[0] not in p.read_text():p.write_text(summary+p.read_text() if p.name=='README.md' else p.read_text()+'\n'+summary)
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json']
assert max(x['bytes'] for x in files)<16*2**20
atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)))
print(json.dumps(dict(files=len(files),bytes=sum(x['bytes'] for x in files))))
