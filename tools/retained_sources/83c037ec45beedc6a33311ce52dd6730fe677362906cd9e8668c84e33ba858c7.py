"""Put the user's stop instruction above historical continuation snapshots."""
import hashlib
import json
from pathlib import Path

PROJECT=Path('/home/CNS2025331827/docs/bc+rl_RSS')
ROOT=PROJECT/'outputs/visuotactile/run/ab_next_stage_20261203_01'
OUT=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01'
read=lambda p:json.loads(p.read_text())
stop=read(ROOT/'frontend_adapt12501_stop_after_round.json')
assert stop['status']=='stopped_after_current_round'
assert (PROJECT/'research_docs/AB_FRONTEND_ADAPT125_20261204_REPORT.md').exists()
d=read(ROOT/'frontend_adapt12501_local_audit_v1/summary.json')
t=read(ROOT/'frontend_adapt12501_local_training_complete.json')
summary='## 2026-12-04 本轮训练、完整自主评估与报告收尾；按用户指令停止\n\n'
summary+='用户最后指令：“训练评估上传完这一轮，给出一个完整的训练和结果报告，然后就不要再做其他任务了”。本轮 `frontend_adapt12501` 已闭合；下方继续研究/运行中条目均为历史快照，不授权重启。无后续自动训练、采集、在线PPO或新基线；最终291203200–231继续封存。\n\n'
summary+='A/B各前端8遍/504optimizer+EMA更新，匹配131条nominal后局部60遍/10852更新；26165实际执行标签，原后端核心冻结。'
for row in d['cohorts']:
    summary+=f"{row['role']} {row['cohort']}严格{row['confirmed_success']}/8，合法{row['legal_complete']}、非法{row['illegal']}、技术未知{row['technical_unknown']}；"
summary+='反复打开开发，不是独立终测，不晋升；80–90%未实现。\n\n'
summary+=f"两训练owner并集{t['owner_union_s']/60:.3f}分钟，开发owner并集{d['owner_union_s']/60:.3f}分钟；全部本轮owner/monitor/调度进程已退出，非GPU小时。完整中文报告：`research_docs/AB_FRONTEND_ADAPT125_20261204_REPORT.md`，包括真实年龄、完整权重SHA、曲线、失败阶段、配对结果、全链时延和复核入口。源码、轻量数值与回执发布既有大仓分支；原始RGB-D/HDF5/视频/权重/缓存留本机。\n\n"
for path in [PROJECT/'AGENTS.md',PROJECT/'research_docs/SESSION_HANDOFF.md',PROJECT/'research_docs/CHANGELOG.md',PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md',OUT/'README.md']:
    text=path.read_text()
    assert summary.splitlines()[0] not in text
    path.write_text(summary+text)
p=PROJECT/'research_docs/README.md'
p.write_text('## 2026-12-04 A/B 本轮完整报告与停止状态\n\n[训练、完整自主结果与交付报告](AB_FRONTEND_ADAPT125_20261204_REPORT.md)。本轮已完成，按用户指令停止；旧运行中条目保留为历史，不自动重启。\n\n'+p.read_text())
files=[]
for p in sorted(OUT.rglob('*')):
    if not p.is_file() or p==OUT/'manifest.json':continue
    files.append(dict(path=str(p.relative_to(OUT)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
assert max(x['bytes'] for x in files)<16*2**20
(OUT/'manifest.json').write_text(json.dumps(dict(files=files,total_bytes=sum(x['bytes'] for x in files)),indent=2)+'\n')
print(json.dumps(dict(stopped=True,manifest_files=len(files),manifest_bytes=sum(x['bytes'] for x in files))))
