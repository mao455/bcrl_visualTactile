"""Publish completed R02 learning and pending development registration."""
import gzip,json,shutil
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01'
training=read(ROOT/'r02_training_complete.json');assert training['complete']
receipts=[]
def copy(source,target=None):
    target=target or out/source.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True)
    if source.suffix in ('.log','.jsonl'):
        target=target.with_suffix(target.suffix+'.gz')
        with source.open('rb') as src,target.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as dst:shutil.copyfileobj(src,dst)
    else:shutil.copy2(source,target)
    receipts.append(dict(source=str(source),source_sha256=sha256(source),published=str(target.relative_to(out)),published_sha256=sha256(target)))
for role in 'AB':
    parent=ROOT/f'correction_r02_{role}_e60_attempt01';assert read(parent/'project_exit.json')['children_reaped']
    for p in sorted(parent.rglob('*')):
        if p.is_file() and not p.is_symlink() and p.suffix in ('.json','.jsonl','.log','.png'):copy(p)
    for name in ['plan.json','session.json']:
        copy(ROOT/f'r02_eval_{role}_e60_attempt01'/name)
for name in ['r02_training_complete.json','r02_front_exposure_final.json','r02_rear_A_final_audit.json','r02_rear_B_final_audit.json','r02_learning_to_eval.json']:copy(ROOT/name)
for name in ['audit_r02_training.py','audit_r02_rear.py','audit_r02_front_exposure.py','prepare_r02_eval.py','audit_r02_eval.py','advance_r02_eval.py','startup_guard_attempt.py','publish_r02_complete_training.py']:copy(ROOT/'staging'/name,out/'reproduction_scripts'/name)
summary=f'''## 2026-12-04 第二轮完整A/B学习完成，16自主开发进行中

A H24/K6、B真正H12/K3各前端60轮/2640有效更新、匹配新SHA的93源16锚点批量缓存、后端60轮/7773更新。固定末轮，87训练/6验证、DDIM16与原动作/本体/52几何归一化保持。973新纠偏合法tick在各自前后端均60不同成功更新，后端全18746合法tick也恰60；实际父参数与已学几何分支完整继承，门禁2步不计正式年龄。

前端末轮A dec461122bd0708eec59fa3397ebd6f565906f78ceccdcb4f2e06005dc1336dc、B bd826a6bf2f28a37bae75fdd47c5dc0dddbb5fd2968d8177dabfb2a37abca91f；完整pair与缓存身份见r02_training_complete.json。两学习owner已回收，认证并行墙钟{training['learning_owner_union_seconds']/60:.3f}分钟，含准备/门禁/缓存/验证，非GPU小时。01:04两组均完成，早于此前01:10–01:45估计窗口；没有恢复或弃用正式尾步。

两角色各8个完整自主开发已自动启动，当前尚未全部闭合，不把学习检查或专家救回当作自主成功。部署使用已验证的同拍估计复用；失锁重初始化仍隔离暂存，未进入活动worker。最终291203200–231未打开，正式旧A/B与全部数据、失败证据保持。完整原始载荷/大权重留原机，公开轻量更新回执、身份与复现代码。

'''
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
    p=PROJECT/name
    if summary.splitlines()[0] not in p.read_text():p.write_text(summary+p.read_text())
for p in [PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md',out/'README.md']:
    if summary.splitlines()[0] not in p.read_text():p.write_text((summary+p.read_text() if p.name=='README.md' else p.read_text()+'\n'+summary).rstrip()+'\n')
atomic_json(out/'r02_complete_training_copy_receipts.json',receipts)
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json']
assert max(x['bytes'] for x in files)<16*2**20
atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)))
print(json.dumps(dict(copied=len(receipts),files=len(files),bytes=sum(x['bytes'] for x in files))))
