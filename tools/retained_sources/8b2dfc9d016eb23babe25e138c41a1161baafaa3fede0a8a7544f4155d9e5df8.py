"""Publish CPU diagnostics and staged target provenance, never as completed learning."""
import gzip,json,shutil,time
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json

out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01'
assert (out/'recurrent_closed_copy_receipts.json').exists()
receipts=[]
paths=[ROOT/name for name in [
 'recurrent_local_r04_fit_cpu.json','sensor_teacher_alignment_registration.json',
 'sensor_teacher_alignment_diagnostic.json']]
paths+=list((ROOT/'sensor_aligned_targets_staged_v1').glob('*'))
for name in ['audit_recurrent_local_r04_fit','diagnose_sensor_teacher_alignment',
             'stage_sensor_aligned_targets','advance_recurrent_to_fresh16']:
 paths.extend(ROOT/'staging'/(name+suffix) for suffix in ['.py','.log'])
paths.append(Path(__file__))
for p in paths:
 if not p.is_file():continue
 assert not p.is_symlink() and p.suffix in ['.json','.py','.npz','.log'] and p.stat().st_size<16*2**20
 target=out/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True)
 if p.suffix=='.log':
  # Coordinator may still append; publish an explicitly timed snapshot.
  data=p.read_bytes();target=target.with_suffix('.snapshot.log.gz')
  with target.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as dst:dst.write(data)
  import hashlib
  digest=hashlib.sha256(data).hexdigest()
 else:shutil.copy2(p,target);digest=sha256(p)
 receipts.append(dict(source=str(p),source_snapshot_sha256=digest,published=str(target.relative_to(out)),published_sha256=sha256(target),utc=time.time()))
title='## 2026-12-04 08:10 传感一致教师目标仅离线暂存'
summary=title+'''\n\n连续记忆32开发闭合后，按预登记排序选择A局部R04、B前缀建议头进入新16开发，与各自H/K完整父本比较，共64机会，运行中；选择涉及反复打开的开发集，不能称收益已泛化。下一批预计08:40–09:00闭合，依实时进度修订。上一批两角色各60轮/9311更新的学习已在07:49:44完成，owner并集28.543分钟；完整32开发另16.172分钟。\n\n116完整历史的CPU条件拟合未支持GRU胜过简单中心门：6验证手MSE A中心1.19274e-4、GRU1.20350e-4，B中心1.50906e-4、GRU1.54063e-4 rad²；零门命令保持。该结果不能替代自主评估。\n\n4登记训练源与6验证的教师重放先核验原生actor输出最大误差<1.4e-5，再以实际RGB-D/FK几何、本体和前拍执行目标构建因果140维actor。原生噪声/延迟与传感输入下的教师建议差异明显，但这不是接口错误或学生因果瓶颈证明。110训练历史的22422原监督拍已离线生成传感一致、未执行教师建议；原标签/数据/nominal不写入，6验证标签不变，无新增前缀监督。全历史教师从零状态推进，当前均值经原生映射及原执行器、无随机动作延迟，目标来源和时序随机性均明确改变。4条记录原生延迟映射复核<1e-6rad；建议未执行、未准入实际专家标签、未正式训练，下一学习决定等待完整新16结果。\n\nCPU暂存与两路物理并行，不新增GPU owner、不热改运行源码。最终32仍封存，80–90%未实现。\n\n'''
selection=read(ROOT/'fresh_development16_selection.json')
assert selection['models']['A']['candidate_audit']=='local_feedback_r04_audit_v1'
assert selection['models']['B']['candidate_audit']=='shadow_prefix_r04_audit_v1'
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md','research_docs/evidence/ab_next_stage_20261203_01/README.md']:
 p=PROJECT/name
 if title not in p.read_text():p.write_text(summary+p.read_text())
p=PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md'
if title not in p.read_text():p.write_text(p.read_text()+'\n'+summary)
atomic_json(out/'sensor_teacher_diagnostic_copy_receipts.json',receipts)
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json']
atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(r['bytes'] for r in files)))
print(json.dumps(dict(copied=len(receipts),files=len(files))))
