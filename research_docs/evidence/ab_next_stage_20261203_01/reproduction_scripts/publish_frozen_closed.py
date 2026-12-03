"""Publish the closed matched rear comparison, including every technical attempt."""
import gzip,json,shutil
import h5py,numpy as np
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import export_evaluation
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01'
comparison=read(ROOT/'frozen_rear_comparison.json');assert comparison['complete'] and comparison['all_attempts_reaped']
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
  for root in sorted(ROOT.glob(f'r03_frozen_eval_{variant}_{role}_attempt*')):
   assert read(root/'project_exit.json')['children_reaped'];export_evaluation(root,out/root.relative_to(ROOT))
   if not (root/'project_complete.json').exists():continue
   for case in read(root/'plan.json')['cases']:
    p=root/case['name'];values={}
    with h5py.File(p/'numeric.h5') as f:
     tr=f['episode/transition']
     for name in ['step_id','time_before_s','time_after_s','target_after_rad','expert_shadow_command']:values[name]=tr[name][:]
     values['native_complete']=tr['native_success_diagnostic/complete'][:]
     for when in ['before','after']:values['joint_position_'+when]=tr[f'diagnostics_{when}/joint_position_rad'][:]
    assert not values['expert_shadow_command'].any()
    np.savez_compressed(out/p.relative_to(ROOT)/'authority_inputs.npz',**values)
 for p in (ROOT/f'r03_frozen_{variant}_audit_v2').glob('*'):
  if p.is_file():copy(p)
 copy(ROOT/f'frozen_{variant}_online_geometry_audit.json')
for name in ['frozen_rear_comparison.json','frozen_rear_eval_transition.json','frozen_late_fit_cpu.json','frozen_retention_cpu.json']:copy(ROOT/name)
for name in ['audit_frozen_rear_eval.py','audit_frozen_comparison.py','audit_frozen_online_geometry.py','audit_frozen_late_fit.py','audit_frozen_retention.py','publish_frozen_closed.py']:
 copy(ROOT/'staging'/name,out/'reproduction_scripts'/name)
parts=[]
for variant in ['new','old']:
 audit=read(ROOT/f'r03_frozen_{variant}_audit_v2/summary.json')
 for r in audit['summaries']:
  t=next(x for x in audit['timing'] if x['role']==r['role'] and x['phase']=='all')['observation_to_next_observation_s']
  parts.append(f"{'新92' if variant=='new' else '旧87'} {r['role']} {r['confirmed_success']}/8，合法{r['legal_complete']}/8、技术未知{r['technical_unknown']}，循环p50/p95 {t['p50']*1000:.2f}/{t['p95']*1000:.2f}ms")
summary='## 2026-12-04 冻结前端等更新四臂自主开发闭合\n\n'+'；'.join(parts)+'。32唯一机会闭合；新旧同角色1979更新、同R02前端/后端父本，数据与逐tick曝光不同。不得把专家救回或条件拟合当自主成功，未达到80–90%。\n\n'
for r in comparison['summaries']:
 p=r['paired_new_minus_old'];summary+=f"{r['role']}新−旧：胜{p['wins']}负{p['losses']}同成{p['both_success']}同败{p['both_failure']}，差{p['paired_difference_pp']:.1f}pp，保守95%区间{p['conservative_paired95_pp']}pp。"
summary+=f"16组可观测初态{comparison['initial_exact']}逐值同、{comparison['initial_within_1e5']}在1e-5内；非隐藏物理精确反事实。\n\n"
summary+=f"实际{comparison['worker_attempts']}worker尝试，{comparison['technical_constructor_attempts']}动作前构造超时，全部owner与子进程回收；认证并集{comparison['owner_union_s']/60:.3f}分钟，包含等待失败，非GPU小时。物理失败不重跑、未替换family。\n\n"
summary+='535新增晚段标签的同历史CPU重放中，新池臂/手拟合均改善，旧池等更新无同幅度改善；全98完整历史进一步核验：原87池前120拍拟合未普遍退化，6验证改善很小，不能将闭环早期失效直接等同条件拟合遗忘。全程估计与近孔误差分列；额外离线分析0优化器更新、0新物理。\n\n'
summary+='正式原A/B及所有中间完整pair保留；最终291203200–231仍未打开。本轮继续以完整自主结果决定局部反馈学习，尚无新变体自主收益。大权重、原始HDF5/RGB-D/视频仍留本机，轻量数值、全部更新回执和代码发布大仓既有分支。\n\n'
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
 p=PROJECT/name
 if summary.splitlines()[0] not in p.read_text():p.write_text(summary+p.read_text())
for p in [PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md',out/'README.md']:
 if summary.splitlines()[0] not in p.read_text():p.write_text((summary+p.read_text() if p.name=='README.md' else p.read_text()+'\n'+summary).rstrip()+'\n')
atomic_json(out/'frozen_closed_copy_receipts.json',receipts)
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json']
assert max(x['bytes'] for x in files)<16*2**20
atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)))
print(json.dumps(dict(copied=len(receipts),files=len(files),bytes=sum(x['bytes'] for x in files))))
