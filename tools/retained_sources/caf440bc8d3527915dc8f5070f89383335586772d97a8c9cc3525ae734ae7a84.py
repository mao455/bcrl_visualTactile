"""Publish both audited local learners and all registered autonomous attempts."""
import gzip,json,shutil
import h5py,numpy as np
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import export_evaluation
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01'
training=read(ROOT/'local_feedback_training_complete.json');assert training['complete']
audit=read(ROOT/'local_feedback_audit_v1/summary.json')
assert len(audit['summaries'])==2
transition=read(ROOT/'local_feedback_eval_transition.json');assert transition['finished_utc']
receipts=[]
def copy(p,target=None):
 target=target or out/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True)
 assert p.stat().st_size<16*2**20
 if p.suffix in ['.log','.jsonl']:
  target=target.with_suffix(target.suffix+'.gz')
  with p.open('rb') as src,target.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as dst:shutil.copyfileobj(src,dst)
 else:shutil.copy2(p,target)
 receipts.append(dict(source=str(p),source_sha256=sha256(p),published=str(target.relative_to(out)),published_sha256=sha256(target)))
for role in 'AB':
 root=ROOT/f'local_feedback_{role}_e60_attempt01';assert read(root/'project_exit.json')['children_reaped']
 for p in sorted(root.rglob('*')):
  if p.is_file() and not p.is_symlink() and p.suffix in ['.json','.jsonl','.log','.png']:copy(p)
 copy(ROOT/f'local_feedback_{role}_final_audit.json')
 for root in sorted(ROOT.glob(f'local_feedback_eval_{role}_e60_attempt*')):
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
for p in (ROOT/'local_feedback_audit_v1').glob('*'):
 if p.is_file():copy(p)
for name in ['local_feedback_training_complete.json','local_feedback_eval_transition.json','local_feedback_fit_cpu.json','local_feedback_online_geometry_audit.json','local_feedback_fit_diagnostic.json','local_zero_diagnostic.json','local_zero_kernel_diagnostic.json','development_matrix.json','development_matrix.csv']:copy(ROOT/name)
for name in ['audit_local_feedback_training.py','prepare_local_feedback_eval.py','advance_local_feedback_eval.py','audit_local_feedback_eval.py','audit_local_feedback_complete.py','audit_local_feedback_fit.py','audit_local_feedback_fit_v2.py','audit_local_feedback_fit_diagnostic.py','diagnose_local_zero.py','diagnose_local_zero_kernels.py','audit_local_feedback_online_geometry.py','development_matrix.py','publish_local_closed.py']:
 copy(ROOT/'staging'/name,out/'reproduction_scripts'/name)
for name in ['local_feedback_fit_cpu.log','local_feedback_fit_cpu_v2.log','local_feedback_fit_diagnostic.log','diagnose_local_zero.log']:copy(ROOT/'staging'/name,out/'reproduction_logs'/name)
parts=[]
for r in audit['summaries']:
 t=next(x for x in audit['timing'] if x['role']==r['role'] and x['phase']=='all')['observation_to_next_observation_s']
 parts.append(f"{r['role']} {r['confirmed_success']}/8，合法{r['legal_complete']}/8、技术未知{r['technical_unknown']}，完整循环p50/p95 {t['p50']*1000:.2f}/{t['p95']*1000:.2f}ms")
summary='## 2026-12-04 局部反馈60轮学习与完整自主开发闭合\n\n'+'；'.join(parts)+'。只涉及既有8开发family，不是独立终测。80–90%目标仍未实现。\n\n'
for r in training['rows']:
 summary+=f"{r['role']}固定60完整轮、实际{r['actual_adapter_updates']}次优化器更新，其中正梯度{r['positive_gradient_optimizer_updates']}、零梯度{r['zero_gradient_optimizer_updates']}；原前端与原后端参数全部逐值保持。{r['gradient_eligible_population']}个门正值合法tick各{r['eligible_minimum_distinct_updates']}不同更新，资格不证明逐标签非零梯度；零门标签单独保留、不冒充局部头有效曝光。"
summary+=f"两学习owner全回收，含缓存/门禁/验证/等待的并集{training['owner_union_s']/60:.3f}分钟，非GPU小时。\n\n"
for r in audit['summaries']:
 p=r['paired'];summary+=f"{r['role']}相对继承完整父本：胜{p['wins']}负{p['losses']}同成{p['both_success']}同败{p['both_failure']}，保守95%界{p['conservative_paired95_pp']}pp。"
summary+=f"16组可观测初态{audit['initial_exact']}逐值同、{audit['initial_within_1e5']}在1e-5内；不是隐藏状态精确反事实。新92数据与局部架构同时变化，不作单一因素归因。\n\n"
summary+='真实新后缀352帧CUDA门禁通过，临时2步排除于正式年龄。全98完整历史CPU重放按真实部署的requires_grad=False核验零门命令逐值保持；首版未对齐父本参数标志导致最大1.1921e-7rad差，失败与原诊断保留，不能声称两种CPU路径逐值相同。近孔估计误差和失锁、实际在线门条件另列，真值只离线评分。完整pair/SHA、逐更新回执及全部开发技术尝试保留。最终291203200–231尚未打开，正式原A/B保持，继续根据完整自主证据推进；大权重/原始HDF5/RGB-D/视频留本机。\n\n'
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
 p=PROJECT/name
 if summary.splitlines()[0] not in p.read_text():p.write_text(summary+p.read_text())
for p in [PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md',out/'README.md']:
 if summary.splitlines()[0] not in p.read_text():p.write_text((summary+p.read_text() if p.name=='README.md' else p.read_text()+'\n'+summary).rstrip()+'\n')
atomic_json(out/'local_closed_copy_receipts.json',receipts)
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json']
assert max(x['bytes'] for x in files)<16*2**20
atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)))
print(json.dumps(dict(copied=len(receipts),files=len(files),bytes=sum(x['bytes'] for x in files))))
