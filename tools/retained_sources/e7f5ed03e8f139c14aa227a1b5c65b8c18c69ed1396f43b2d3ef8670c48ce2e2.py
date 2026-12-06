"""Publish actual teacher completion and a truthful snapshot of new learning."""
import gzip,json,shutil,time
from pathlib import Path
import h5py,numpy as np
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01';receipts=[]
def copy(p):
 if p.is_symlink() or not p.is_file():return
 dest=out/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);assert p.stat().st_size<16*2**20
 if p.suffix in ['.log','.jsonl']:
  dest=dest.with_suffix(dest.suffix+'.gz')
  with p.open('rb') as src,dest.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as dst:shutil.copyfileobj(src,dst)
 else:shutil.copy2(p,dest)
 receipts.append(dict(source=str(p),source_sha256=sha256(p),published=str(dest.relative_to(out)),published_sha256=sha256(dest)))
collection=ROOT/'sensor_teacher_round01_attempt01';data=collection/'learning_data_attempt01';assert read(data/'project_exit.json')['children_reaped'];transition=read(collection/'transition.json');intervals=[]
for row in transition['attempts']:
 root=Path(row['root']);assert read(root/'project_exit.json')['children_reaped'];intervals.append([read(root/'project_job_started.json')['utc'],read(root/'project_exit.json')['utc']])
 for p in root.rglob('*'):
  if p.suffix in ['.json','.jsonl','.log']:copy(p)
 for entry in read(root/'sensor_teacher_entries.json').values():
  path=Path(entry['path']).parent.parent;values={}
  with h5py.File(path/'numeric.h5') as f:
   tr=f['episode/transition'];obs=f['episode/obs']
   for key in ['step_id','target_after_rad','target_before_rad','submitted_action','expert_shadow_command','expert_actor_input_diagnostic','expert_raw_mean']:values[key]=tr[key][:]
   values['proprio']=obs['proprio'][:];values['native_complete']=tr['native_success_diagnostic/complete'][:]
  assert np.array_equal(values['submitted_action'],values['expert_shadow_command'])
  dest=out/path.relative_to(ROOT)/'actual_expert_execution.npz';dest.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest,**values)
for p in collection.glob('*.json'):copy(p)
for p in data.rglob('*'):
 if p.suffix in ['.json','.jsonl','.log'] and not p.is_symlink():copy(p)
for p in (ROOT/'sensor_geometry_sensor_teacher01_v1').glob('*.json'):copy(p)
for name in ['sensor_teacher01_learning_decision.json','sensor_teacher01_source_installation.json','sensor_teacher01_local_jobs_attempt01.json','sensor_teacher01_local_learning_transition01.json','sensor_teacher01_local_eval_transition01.json']:
 p=ROOT/name
 if p.exists():copy(p)
for role in 'AB':
 for p in (ROOT/f'sensor_teacher01_local_{role}_e60_attempt01').rglob('*'):
  if p.suffix in ['.json','.jsonl','.log'] and not p.is_symlink():copy(p)
for p in (ROOT/'staging/sensor_teacher01_learning').rglob('*'):
 if p.suffix in ['.py','.json','.log']:copy(p)
for name in ['sensor_teacher_data_pipeline.py','register_sensor_teacher_data.py','publish_sensor_teacher01_progress.py']:copy(ROOT/'staging'/name)
reg=read(ROOT/'sensor_teacher01_local_A_e60_attempt01/registration.json');gate=reg['expected_gradient_eligible_population'];updates=reg['predicted_updates']
merged=[]
for start,end in sorted(intervals):
 if merged and start<=merged[-1][1]:merged[-1][1]=max(end,merged[-1][1])
 else:merged.append([start,end])
atomic_json(out/'sensor_teacher01_collection_summary.json',dict(complete=True,opportunities=8,legal_complete=8,confirmed_teacher_success=8,admitted_demonstrations=8,actual_executed_ticks=2561,technical_unknown=0,illegal=0,physical_retries=0,all_owners_reaped=True,owner_union_s=sum(b-a for a,b in merged),not_AB_autonomous_success=True,training_ids=list(read(data/'A/state_data/data.json')['aggregation']['new_training_ids']),final_test_opened=False))
title='## 2026-12-04 实际传感教师8示范闭合，118池中心门学习启动'
summary=title+f'\n\n登记训练291204140–147共8次实际传感条件教师示范全部合法完整且成功，0非法、0技术未知、0重跑，实际执行2561拍，全部owner回收。原冻结1024LSTM教师、原生动作延迟与执行器保持；actor140、提交命令、实际目标、达到q及逐拍RGB-D通过准入。这是教师采集，不能称A/B自主成功。\n\n新118训练/6验证已构建；原110记录、原22422执行标签及所有旧mask保留，新增完整实际示范2561标签，总24983。原30动作/本体affine和几何affine保持，124历史中116缓存逐SHA复用，8新历史独立RGB-D/FK完整重放条件与实际教师actor逐拍逐值相同。新数据合同显式区分完整示范与接管后缀，90项相关回归通过；安装时本项目owner全部回收，无热改。\n\n11:55两路启动中心距离门局部头学习：同原冻结完整父本、共同初始化、197→256→256→29结构、A H24/K6、B真正H12/K3、DDIM16、修复估计器与原执行器，固定60完整轮，预登记{updates}次更新，{gate}门正值标签。新增数据与更新数同时变化，不称等更新对照。原前端和原后端冻结，无未执行建议overlay。旧nominal仅在源记录/视觉/父本/affine/HK/采样身份核验后重绑定数据SHA，真实新源CUDA加载和临时更新门禁在正式学习前；本条为启动快照，不声称训练闭合或自主收益。\n\n按近期吞吐估计双路学习15–25分钟，随后完整32开发另15–25分钟，新增缓存和共享GPU等待按实际更新估计，不保证完成时刻。当前GPU另有其他项目进程，本轮仅管理自身owner。后续完整结果再决定学习方向；不得用教师8/8替代学生结果。\n\n上一质量门32开发A旧8/新8为1/8、0/8，B为0/8、1/8，不晋升。最终291203200–231仍封存，80–90%未实现，新基线取消。代码、轻量实际数值与回执发布大仓；原始HDF5/RGB-D/视频、权重及缓存留本机。\n\n'
for p in [PROJECT/'AGENTS.md',PROJECT/'research_docs/SESSION_HANDOFF.md',PROJECT/'research_docs/CHANGELOG.md',out/'README.md']:
 if title not in p.read_text():p.write_text(summary+p.read_text())
p=PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md';s=p.read_text()
if title not in s:s+='\n'+summary
start=s.index('截至12月4日');end=s.index('截至目前的完整开发矩阵',start)
s=s[:start]+f'截至12月4日，8次新训练传感条件教师示范全部成功并准入2561实际执行标签；不属于A/B自主成功。118训练/6验证已就绪，A/B中心门各60轮、预登记{updates}更新启动。最终32封存，80–90%未实现。\n\n'+s[end:];p.write_text(s.rstrip()+'\n')
atomic_json(out/'sensor_teacher01_progress_copy_receipts.json',receipts)
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json'];atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)))
print(json.dumps(dict(copied=len(receipts),files=len(files),updates=updates,eligible=gate)))
