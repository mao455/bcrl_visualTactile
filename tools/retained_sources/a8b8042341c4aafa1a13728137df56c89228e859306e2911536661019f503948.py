"""Publish completed center-gate learning, pending autonomy and bounded CPU probes."""
import gzip,json,shutil,time
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01';training=read(ROOT/'shadow_prefix_r04_training_complete.json');assert training['complete'];receipts=[]
def copy(p,target=None):
 target=target or out/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);assert p.stat().st_size<16*2**20
 if p.suffix in ['.log','.jsonl']:
  target=target.with_suffix(target.suffix+'.gz')
  with p.open('rb') as src,target.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as dst:shutil.copyfileobj(src,dst)
 else:shutil.copy2(p,target)
 receipts.append(dict(source=str(p),source_sha256=sha256(p),published=str(target.relative_to(out)),published_sha256=sha256(target)))
for role in 'AB':
 root=ROOT/f'shadow_prefix_r04_{role}_u9311_attempt01';assert read(root/'project_exit.json')['children_reaped']
 for p in sorted(root.rglob('*')):
  if p.is_file() and not p.is_symlink() and p.suffix in ['.json','.jsonl','.log','.png']:copy(p)
 copy(ROOT/f'shadow_prefix_r04_{role}_final_audit.json')
for name in ['shadow_prefix_r04_training_complete.json','shadow_prefix_r04_fit_cpu.json','shadow_prefix_r04_fit_cpu_v2.json','shadow_prefix_r04_fit_transition.json','teacher_memory_span_registration.json','teacher_memory_span_v1.json','geometry_long_history_probe_v1.json']:copy(ROOT/name)
for folder,destination in [('recurrent_local','staged_recurrent_local')]:
 for p in (ROOT/'staging'/folder).rglob('*'):
  if p.is_file() and p.suffix in ['.py','.json','.log']:copy(p,out/destination/p.relative_to(ROOT/'staging'/folder))
for name in ['audit_shadow_prefix_r04_fit.py','advance_shadow_prefix_fit_cpu.py','audit_teacher_memory_span.py','probe_long_geometry_history.py','publish_shadow_learning.py']:copy(ROOT/'staging'/name,out/'reproduction_scripts'/name)
for name in ['advance_shadow_prefix_fit_cpu.log','shadow_prefix_r04_fit_cpu.log','teacher_memory_span_v1.log','geometry_long_history_probe_v1.log']:copy(ROOT/'staging'/name,out/'reproduction_logs'/name)
atomic_json(out/'shadow_prefix_r04_evaluation_launch_snapshot.json',dict(snapshot_utc=time.time(),transition=read(ROOT/'shadow_prefix_r04_eval_transition01.json'),scope='Actual mutable evaluation status captured; not completed outcomes'))
summary='## 2026-12-04 建议监督9311更新完成，32自主开发进行中\n\n'
for r in training['rows']:
 summary+=f"{r['role']}实际9311更新，正梯度{r['positive_gradient_optimizer_updates']}、零梯度{r['zero_gradient_optimizer_updates']}；固定epoch59/group32的last.pt，SHA{r['backend_sha256']}。"
summary+=f"两训练owner已回收，认证并集{training['owner_union_s']/60:.3f}分钟，含准备/门禁/验证/等待，非GPU小时。原22422执行标签总曝光1307361、新1360未执行建议79043，每拍58–59次；与中心门对照同9311更新、不等曝光，原前端/原后端所有张量冻结。07:03已接续32自主开发，尚未闭合，预计07:20–07:30完成，非保证。\n\n"
summary+='真实306帧CUDA门禁含108个新增建议、两临时更新，初始raw/原core状态逐值相同，远区命令与状态保持，原nominal串行复核差<1e-6rad，临时步不计正式学习。116完整记录的CPU条件拟合：1360建议上A手MSE3.896e-4→2.297e-4、余弦0.373→0.617，B4.044e-4→2.418e-4、0.395→0.626；6验证没有普遍改善。这是对未执行建议的拟合，非闭环成功/救回。首拟合JSON沿用legal_ticks字段而含建议，v2更名supervised_ticks，数值不变；原件保留，实际执行与建议分区分别可核验。\n\n'
summary+='教师记忆跨度CPU诊断：同4训练源50固定近孔合法锚点，最近1/12/32/64/128拍从零记忆重放，相对完整教师流的裁剪动作差随跨度减少；128拍臂/手P95约0.0130/0.00465（原生归一化动作单位，非rad）。完整序列CPU重放先核验<1.4e-5。仅证明教师依赖长历史，不证明学生瓶颈。等356维线性读出中，lag16/64/128几何在6验证上几乎无改善，弱于lag1/6/12；不据此扩固定lag网格。\n\n'
summary+='新的128维GRU局部记忆仅隔离暂存：每实际拍读取52几何+当前本体87，输出接原197输入，新增列零初始化；原core保持冻结。595/476真实不等长历史A/B CPU检查通过，共同初始参数/初始输出保持、未来干预因果、缺帧保持、逐拍/整块/双lane容差核验。两临时CPU更新证实新循环参数有梯度且状态随参数变化，因此不能沿用冻结历史复用，训练必须用当前参数重放前缀。未安装、未GPU门禁、未正式学习或物理；是否执行等当前完整自主结果。\n\n'
summary+='A H24/K6、B真正H12/K3，DDIM16和执行器保持；仿真前端10/20Hz、反馈/动作60Hz、物理120Hz不代表墙钟实时。80–90%未实现；最终291203200–231保持封存，原正式模型/数据/失败均保留。轻量证据、源码和实际更新回执发布大仓，原始RGB-D/HDF5/视频/大权重/缓存留本机。\n\n'
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
 p=PROJECT/name
 if summary.splitlines()[0] not in p.read_text():p.write_text(summary+p.read_text())
for p in [PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md',out/'README.md']:
 if summary.splitlines()[0] not in p.read_text():p.write_text((summary+p.read_text() if p.name=='README.md' else p.read_text()+'\n'+summary).rstrip()+'\n')
atomic_json(out/'shadow_learning_copy_receipts.json',receipts)
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json'];atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)));print(json.dumps(dict(copied=len(receipts),files=len(files),bytes=sum(x['bytes'] for x in files))))
