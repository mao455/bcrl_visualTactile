"""Publish all four completed rear fits; autonomous evaluation still pending."""
import gzip,json,shutil
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01'
training=read(ROOT/'frozen_training_complete.json');assert training['complete']
receipts=[]
def copy(p,target=None):
 target=target or out/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True)
 assert p.stat().st_size<16*2**20
 if p.suffix in ['.log','.jsonl']:
  target=target.with_suffix(target.suffix+'.gz')
  with p.open('rb') as src,target.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as dst:shutil.copyfileobj(src,dst)
 else:shutil.copy2(p,target)
 receipts.append(dict(source=str(p),source_sha256=sha256(p),published=str(target.relative_to(out)),published_sha256=sha256(target)))
for variant in ['new','old']:
 for role in 'AB':
  root=ROOT/f'r03_frozen_{variant}_{role}_attempt01';assert read(root/'project_exit.json')['children_reaped']
  for p in sorted(root.rglob('*')):
   if p.is_file() and not p.is_symlink() and p.suffix in ['.json','.jsonl','.log','.png']:copy(p)
  copy(ROOT/f'r03_frozen_{variant}_{role}_final_audit.json')
  for name in ['plan.json','session.json']:copy(ROOT/f'r03_frozen_eval_{variant}_{role}_attempt01'/name)
for name in ['frozen_training_complete.json','frozen_common_cache_audit.json','frozen_rear_training_transition.json']:copy(ROOT/name)
for name in ['audit_frozen_training.py','audit_frozen_common_cache.py','audit_frozen_rear.py','prepare_frozen_rear_eval.py','advance_frozen_rear_eval.py','audit_frozen_rear_eval.py','publish_frozen_training.py']:
 copy(ROOT/'staging'/name,out/'reproduction_scripts'/name)
summary=f'''## 2026-12-04 四组冻结前端后端学习完成，32自主开发已启动

A/B各新92池和旧87池四组均完成1979有效优化器步，固定last.pt，无正式中断/弃用尾步。前端本变体0更新；同角色原R02前端及后端父本、DDIM16、A H24/K6、B真正H12/K3、原动作与归一化保持。四学习owner全回收，并集{training['owner_union_s']/60:.3f}分钟，含缓存/门禁/验证/等待，非GPU小时。

新池每组287468监督/438764因果历史tick，535新标签各15不同成功更新；全新池合法tick14–15次。旧池每组286191监督/422212历史tick，全合法tick15–16次。等更新不等曝光。186共同role/source的每个缓存张量完全一致，数据绑定元信息各自正确。实际末轮完整pair/SHA见frozen_training_complete.json。

门禁选中的r03_B_layout10_train_28817013_phase_near是历史轨迹，不是本轮新增后缀；原脚本名称前缀选择过宽，未伪称专门验过新后缀。98真实完整历史nominal均已实际生成，535新标签的正式更新回执另已审计。门禁保留真实前端参数/部署配置、串行与批量计划误差<1e-6rad，后端父参数逐值继承及两次临时更新通过；临时更新不计正式训练。

32个完整自主开发已按四模型×既有8开发family登记并启动，尚未闭合；环境构造错开、最多2GPU owner、动作前构造挂起300秒/最多3次，其余物理失败不重跑。尚无本轮自主收益结论，最终291203200–231未打开，目标80–90%未实现。\n\n'''
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
 p=PROJECT/name
 if summary.splitlines()[0] not in p.read_text():p.write_text(summary+p.read_text())
for p in [PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md',out/'README.md']:
 if summary.splitlines()[0] not in p.read_text():p.write_text((summary+p.read_text() if p.name=='README.md' else p.read_text()+'\n'+summary).rstrip()+'\n')
atomic_json(out/'frozen_training_copy_receipts.json',receipts)
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json']
assert max(x['bytes'] for x in files)<16*2**20
atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)))
print(json.dumps(dict(copied=len(receipts),files=len(files),bytes=sum(x['bytes'] for x in files))))
