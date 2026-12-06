"""Publish fresh-development registration separately from closed old-family results."""
import json,shutil
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01';root=ROOT/'fresh_local_development_20261204_01';receipts=[]
assert len(read(root/'transition.json')['attempts'])>=1
def copy(p,target=None):
 target=target or out/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True)
 assert p.stat().st_size<16*2**20;shutil.copy2(p,target)
 receipts.append(dict(source=str(p),source_sha256=sha256(p),published=str(target.relative_to(out)),published_sha256=sha256(target)))
for name in ['registration.json','dispatch.json']:copy(root/name)
for job in read(root/'dispatch.json')['jobs']:
 for name in ['plan.json','session.json']:copy(__import__('pathlib').Path(job['root'])/name)
for name in ['prepare_fresh_local_development.py','run_fresh_local_development.py','publish_fresh_local_running.py']:
 copy(ROOT/'staging'/name,out/'reproduction_scripts'/name)
for name in ['ab_final_evaluation.py','test_contract.py','contract_checks.json']:
 copy(ROOT/'staging/final_evaluation'/name,out/'staged_final_contract'/name)
summary='''## 2026-12-04 新8开发family配对复核启动

局部反馈旧8开发已闭合：A1/8，继承父本2/8，胜1负2、原成功保留0；B3/8与父本3/8，胜1负1、保留2。16全部合法完整、0技术未知，两worker已回收，不能宣称可靠提升。完整循环p50/p95 A174.61/277.48ms、B207.05/297.10ms，未达到60Hz墙钟实时。

新增开发291204000–007经本机登记/plan/registry元数据排重后，冻结A/B各自父本与局部头共4完整pair，登记32自主机会，03:02启动。最多2GPU owner，构造错开，动作前300秒/最多3次，物理失败不重跑/不换family。使用同100mm实际布局、原执行器与DDIM16，A H24/K6、B真正H12/K3。此批用途为检查反复使用旧8开发之后的泛化与保持，不能当独立终测；此时结果未闭合。按当前实测估计03:20–03:35完成该批，非保证。

局部学习本身已于02:53完成：两组各60完整轮/7994更新，包含准备缓存门禁的owner并集24.225分钟。全98历史零门命令核验按真实部署的冻结参数标志通过；首版未对齐requires_grad标志的1.1921e-7rad CPU差及失败回执保留。新旧开发结果和全程失锁均分列，不用近孔统计掩盖远段失效。

最终291203200–231继续封存；新的128机会终测合同适配仅在隔离staging准备，14项合成元数据检查通过，未安装、未打开终测、未声称真实执行通过。原正式A/B和所有中间完整pair/数据保持，原始大载荷仍留本机；轻量数值、代码和完整实际更新回执发布大仓既有分支。\n\n'''
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
 p=PROJECT/name
 if summary.splitlines()[0] not in p.read_text():p.write_text(summary+p.read_text())
for p in [PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md',out/'README.md']:
 if summary.splitlines()[0] not in p.read_text():p.write_text((summary+p.read_text() if p.name=='README.md' else p.read_text()+'\n'+summary).rstrip()+'\n')
atomic_json(out/'fresh_local_running_copy_receipts.json',receipts)
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json']
atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)))
print(json.dumps(dict(files=len(files),bytes=sum(x['bytes'] for x in files),copied=len(receipts))))
