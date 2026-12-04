"""Export completed recurrent learning and autonomy with actual counters and times."""
import datetime,gzip,json,shutil,time,zoneinfo
from pathlib import Path
import h5py,numpy as np
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import export_evaluation

def publish():
 out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01'
 training=read(ROOT/'recurrent_local_r04_training_complete.json');audit=read(ROOT/'recurrent_local_r04_audit_v1/summary.json')
 assert training['complete'] and audit['complete'];receipts=[]
 def copy(p,target=None):
  target=target or out/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True)
  assert p.stat().st_size<16*2**20
  if p.suffix in ['.log','.jsonl']:
   target=target.with_suffix(target.suffix+'.gz')
   with p.open('rb') as src,target.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as dst:shutil.copyfileobj(src,dst)
  else:shutil.copy2(p,target)
  receipts.append(dict(source=str(p),source_sha256=sha256(p),published=str(target.relative_to(out)),published_sha256=sha256(target)))
 for role in 'AB':
  run=ROOT/f'recurrent_local_r04_{role}_e60_attempt01';assert read(run/'project_exit.json')['children_reaped']
  for p in sorted(run.rglob('*')):
   if p.is_file() and not p.is_symlink() and p.suffix in ['.json','.jsonl','.log','.png']:copy(p)
  copy(ROOT/f'recurrent_local_r04_{role}_final_audit.json')
 for row in read(ROOT/'recurrent_local_r04_eval_transition01.json')['attempts']:
  run=Path(row['root']);assert read(run/'project_exit.json')['children_reaped'];export_evaluation(run,out/run.relative_to(ROOT))
  for case in read(run/'plan.json')['cases']:
   p=run/case['name'];result=read(p/'result.json') if (p/'result.json').exists() else {}
   if not result.get('software_complete') or not result.get('legal'):continue
   values={}
   with h5py.File(p/'numeric.h5') as f:
    tr=f['episode/transition']
    for key in ['step_id','time_before_s','time_after_s','target_after_rad','expert_shadow_command']:values[key]=tr[key][:]
    values['native_complete']=tr['native_success_diagnostic/complete'][:]
    for when in ['before','after']:values['joint_position_'+when]=tr[f'diagnostics_{when}/joint_position_rad'][:]
   assert not values['expert_shadow_command'].any();np.savez_compressed(out/p.relative_to(ROOT)/'authority_inputs.npz',**values)
 for p in (ROOT/'recurrent_local_r04_audit_v1').glob('*'):
  if p.is_file():copy(p)
 for name in ['recurrent_local_r04_training_complete.json','recurrent_local_r04_online_geometry_audit.json','recurrent_local_r04_learning_transition01.json','recurrent_local_r04_eval_transition01.json','fresh_development16_selection_rule.json','fresh_development16_selection.json']:
  p=ROOT/name
  if p.exists():copy(p)
 for p in (ROOT/'staging/fresh_development16').glob('*.py'):copy(p,out/'staged_fresh_development16'/p.name)
 copy(Path(__file__),out/'reproduction_scripts'/Path(__file__).name)
 title='## 2026-12-04 连续局部记忆60轮学习及32自主开发闭合'
 summary=title+'\n\n'
 for row in audit['cohorts']:summary+=f"{row['role']} {row['cohort']}严格{row['confirmed_success']}/8，合法{row['legal_complete']}、非法{row['illegal']}、技术未知{row['technical_unknown']}。"
 summary+='两组均为已打开开发，不能称独立终测；80–90%目标未实现。\n\n'
 for row in training['rows']:
  summary+=f"{row['role']}完成60完整轮/{row['actual_adapter_updates']}更新，正梯度{row['positive_gradient_optimizer_updates']}、零梯度{row['zero_gradient_optimizer_updates']}；{row['legal_tick_population']}实际执行专家标签和{row['gradient_eligible_population']}门正值标签各60不同更新。末轮SHA {row['backend_sha256']}。"
 summary+=f"原前端/原后端逐张量冻结，新增128GRU使用当前参数完整前缀重放，32拍梯度截断；无建议overlay、无冻结状态复用。两学习owner并集{training['owner_union_s']/60:.3f}分钟，含门禁/验证/等待，非GPU小时。\n\n"
 for row in audit['timing']:
  if row['phase']=='all':
   t=row['observation_to_next_observation_s'];summary+=f"{row['role']}完整暖态循环p50/p95 {1000*t['p50']:.2f}/{1000*t['p95']:.2f}ms；"
 summary+=f"开发owner并集{audit['owner_union_s']/60:.3f}分钟，全部回收。仿真前端A10Hz/B20Hz、反馈/动作60Hz、物理120Hz，墙钟未达到60Hz。\n\n"
 summary+='依据预登记开发规则，为新16开发291204020–035选择各一候选与完整父本，共64机会。新16结果尚不在本条记录；最终291203200–231仍封存。正式原A/B、源数据、全部候选和失败保持；上传源码、轻量数值及完整训练回执，原始HDF5/RGB-D/视频/权重/缓存留本机。\n\n'
 for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
  p=PROJECT/name
  if title not in p.read_text():p.write_text(summary+p.read_text())
 p=out/'README.md'
 if title not in p.read_text():p.write_text(summary+p.read_text())
 p=PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md';text=p.read_text()
 if title not in text:text+='\n'+summary
 first=text.index('截至12月4日07:30');end=text.index('截至目前的完整开发矩阵',first)
 overview='截至12月4日，连续局部记忆60轮/9311更新与32自主开发已闭合。'+''.join(f"{r['role']} {r['cohort']}严格{r['confirmed_success']}/8；" for r in audit['cohorts'])
 overview+=f"学习owner并集{training['owner_union_s']/60:.3f}分钟、开发并集{audit['owner_union_s']/60:.3f}分钟，均含等待而非GPU小时。原始时间估计保留在快照中，现以实际回执为准。\n\n新16开发已预留并按登记规则筛选候选，最终32仍封存。目标80–90%未实现；新基线已取消。\n\n"
 p.write_text(text[:first]+overview+text[end:])
 atomic_json(out/'recurrent_closed_copy_receipts.json',receipts)
 files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json']
 atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(r['bytes'] for r in files)))
 print(json.dumps(dict(copied=len(receipts),evidence_files=len(files))))
if __name__=='__main__':publish()
