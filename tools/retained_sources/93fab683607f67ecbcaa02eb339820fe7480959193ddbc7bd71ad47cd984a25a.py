import gzip,json,shutil,time
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01'
for name in ['nominal_prefix_cuda_gate_attempt01','matched_cache_cuda_gate_attempt01']:
 root=ROOT/name
 assert read(root/'project_exit.json')['children_reaped'] and read(root/'result.json')['passed']
 for p in sorted(root.rglob('*')):
  if not p.is_file() or p.is_symlink() or p.suffix not in ('.json','.log'):continue
  dest=out/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True)
  if p.suffix=='.log':
   with p.open('rb') as src,dest.with_suffix('.log.gz').open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as dst:shutil.copyfileobj(src,dst)
  else:shutil.copy2(p,dest)
for role in 'AB':
 root=ROOT/f'dual_geometry_{role}_rear60_attempt01'
 for p in [root/'registration.json',root/'session.json',root/'project_job_started.json',root/role/'configuration.json',root/role/'cache_reuse.json',root/role/'training/configuration.json']:
  dest=out/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
for name in ['prepare_dual_geometry.py','prepare_dual_geometry_eval.py','audit_dual_geometry_rear.py','audit_dual_geometry_eval.py','advance_dual_geometry_eval.py','install_cache_gates.py','publish_cache_and_dual.py']:
 shutil.copy2(ROOT/'staging'/name,out/'reproduction_scripts'/name)
for name in ['matched_cache_installation.json']:shutil.copy2(ROOT/name,out/name)
summary='''## 2026-12-03 匹配缓存CUDA门禁通过，双几何后端60轮并行启动

两实际固定前端的13帧同CUDA缓存重放逐值相同，先前CPU/CUDA相同seed不能等同噪声的失败回执保留。新显式离线批量缓存支持H12/H24与K3/6/12；两组各296帧完整历史，串行/16锚点批量/批量/串行核验，计划最大差9.54e-7rad，视觉/标签/游标/mask保持。A串行4.71/4.47s、批量0.790/0.765s；B串行8.45/8.54s、批量1.142/1.124s。这只是两个固定训练历史的缓存实测，不是全量训练或在线控制加速。原84源缓存未改，之前活动owner全部退出后才安装。

22:34 A/B各自新增60轮后端学习已并行启动：固定本轮前端60与其精确nominal缓存，回到与前端几何对照相同原后端父本、78/6数据、归一化、损失、学习率和deck，只加当前52维估计几何的反馈分支。选择依据为完整前轮各1/8，A4/B5例在15mm之后失败，而近60mm估计位置P95为0.665/0.663mm；不宣称统一因果瓶颈。两组首个实际成功更新的loss与对照逐值一致，分支随后学习。预计约23:00–23:10完成本轮后端训练，之后各8完整自主开发；估计非保证。最终32保持封存，未增加新基线。

'''
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
 p=PROJECT/name;p.write_text(summary+p.read_text())
p=PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md';p.write_text(p.read_text().rstrip()+'\n\n'+summary.rstrip()+'\n')
p=out/'README.md';p.write_text(summary+p.read_text())
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json']
assert max(x['bytes'] for x in files)<16*2**20
atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)))
print(json.dumps(dict(files=len(files),bytes=sum(x['bytes'] for x in files))))
