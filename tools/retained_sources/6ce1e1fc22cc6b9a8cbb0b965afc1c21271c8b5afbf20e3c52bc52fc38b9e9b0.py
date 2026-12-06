"""Publish staged deployment/cache gates and measured learning progress."""
import json,shutil,time
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01'
for directory in ['staging/reinit_runtime','staging/matched_offline']:
 for p in sorted((ROOT/directory).rglob('*')):
  if not p.is_file() or p.is_symlink() or p.suffix not in ('.json','.py','.patch','.npz'):continue
  if p.stat().st_size>5_000_000:raise ValueError('Unexpected large staged artifact')
  dest=out/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
for name in ['prepare_reinit_runtime.py','check_reinit_runtime.py','prepare_matched_offline.py','check_matched_offline.py','gate_matched_offline_cpu.py','status_front_geometry.py','publish_staged_controls.py']:
 shutil.copy2(ROOT/'staging'/name,out/'reproduction_scripts'/name)
for name in ['front_geometry_eta.json','front_geometry_B_e60_attempt01/B/training/finished.json']:
 p=ROOT/name;dest=out/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
summary='''## 2026-12-03 B前端60轮完成，完整学习继续并行

21:34 B真正H12前端完成60轮/2340更新/4680轨迹访问，末轮SHA f1b85b97fe4fca8d089a65565f92f21464a37a2cb6edce9358c0541ed4cd1564；当前生成84源K3匹配缓存，后端60轮尚未完成。A H24/K6前端仍在训练。ETA已纳入实际缓存帧吞吐与历史相同数据后端用时，当前预计完整学习约22:22，保守仍22:15–22:45；不含后续自主开发/终测，不是保证。

独立暂存的失锁修复部署变体真实加载新B前端，在旧坏训练历史前135帧重放与修复缓存、可学几何嵌入逐值一致，实际触发一次重初始化；模型参数SHA与训练profile保持，部署profile单列。错误身份与首拍之后切换被拒绝。只CPU门禁，完整GPU控制器与自主收益尚未验证，未安装或启动变体。

旧离线批量规划只支持H24/K12；新增暂存版本支持H12/H24、K3/K6/K12，用相同逐行噪声流批量运行独立规划条件，因果历史仍逐拍完整重建。114项针对性回归通过；首次10失败中9为测试H12合同缺prediction_window、1为异常文本不兼容，均已修正，首次回执保留。真实新B/13帧历史CPU DDIM16检查含prefix/gap与batch1/2/8，最大差9.54e-7rad。尚无GPU或完整缓存加速实测，也没有改变活动缓存实现。当前两GPU owner保持，终测32仍未打开，正式A/B保留。

'''
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
 p=PROJECT/name;p.write_text(summary+p.read_text())
p=PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md';p.write_text(p.read_text().rstrip()+'\n\n'+summary.rstrip()+'\n')
p=out/'README.md';p.write_text(summary+p.read_text())
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json']
assert len(files)==len({v['path'] for v in files})
atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(v['bytes'] for v in files)))
print(json.dumps(dict(files=len(files),bytes=sum(v['bytes'] for v in files))))
