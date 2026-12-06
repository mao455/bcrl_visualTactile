"""Publish isolated candidate and actual CPU receipts; no autonomous gain implied."""
import json,shutil,time
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01'
assert read(ROOT/'staging/reinit_shared/gate.json')['passed']
for name in ['dual_geometry_phase_diagnostic.json','dual_geometry_phase_diagnostic_attempt02.json','r02_eta_live.json','r02_learning_to_eval.json']:
    shutil.copy2(ROOT/name,out/name)
for name in ['advance_r02_eval.py','check_reinit_shared.py','install_reinit_shared.py','ab_sensor_reinit_gate.py','publish_reinit_shared.py']:
    shutil.copy2(ROOT/'staging'/name,out/'reproduction_scripts'/name)
for p in (ROOT/'staging/reinit_shared').rglob('*'):
    if p.is_file() and p.suffix in ['.py','.json','.patch']:
        target=out/'staged_reinit_shared'/p.relative_to(ROOT/'staging/reinit_shared');target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
for p in (ROOT/'sensor_geometry_reinitialize_r02_v1').glob('*.json'):
    target=out/'sensor_geometry_reinitialize_r02_v1'/p.name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
text='''## 2026-12-04 失锁候选与同拍复用合并暂存，当前续训保持

A/B第二轮完整学习继续并行，已登记各自六阶段完整/回收后才启动8开发的自动衔接，总GPU owner上限2。23:57最近10轮墙钟中位A58.86/B49.18秒，前端估计00:35/00:26，完整学习估计01:10–01:45；估计非保证，不包含自主评估。

此前失锁重初始化候选已与同拍复用合并到隔离staging/reinit_shared，未安装或改变活动worker。真实已训B H12前端135传感帧通过：训练参数/归一化不变，前后端当前52条件与离线重建逐值相同，129拍一次实际重初始化；错误SHA、缺复用及首拍后切换拒绝。完整GPU控制器门禁仅已准备，尚未运行，未证明自主收益。93源/29499帧候选缓存逐源核验后复用原84修复缓存及9条stale<5新历史，无重复估计或统计更新。

双几何16旧开发阶段诊断初次误把native_stage_step（阶段内elapsed tick）当离散阶段，产物明确标为无效并保留；修正使用diagnostics_before/successes，仅A003一拍估计落后，其余逐拍一致。真值只离线评分，此结果不支持普遍阶段错误，也不是因果控制诊断。最终32保持未打开，正式A/B保留。

'''
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
    p=PROJECT/name
    if text.splitlines()[0] not in p.read_text():p.write_text(text+p.read_text())
for p in [PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md',out/'README.md']:
    if text.splitlines()[0] not in p.read_text():p.write_text((text+p.read_text() if p.name=='README.md' else p.read_text()+'\n'+text).rstrip()+'\n')
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json']
atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)))
print(json.dumps(dict(files=len(files),bytes=sum(x['bytes'] for x in files))))
