"""Closed correction evidence and running learned-geometry continuation registration."""
import gzip,json,shutil
import h5py,numpy as np
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import export_evaluation
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01';parent=ROOT/'correction_round03_attempt01'
audit=read(parent/'audit_v2/summary.json');assert audit['admitted_corrections']==5 and audit['admitted_ticks']==535

def copy(p):
 dest=out/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True)
 if p.suffix in ['.log','.jsonl']:
  dest=dest.with_suffix(dest.suffix+'.gz')
  with p.open('rb') as src,dest.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as dst:shutil.copyfileobj(src,dst)
 else:shutil.copy2(p,dest)

for role in 'AB':
 for root in parent.glob(f'collect_{role}_attempt*'):
  assert read(root/'project_exit.json')['children_reaped'];export_evaluation(root,out/root.relative_to(ROOT))
  if not (root/'project_complete.json').exists():continue
  for case in read(root/'plan.json')['cases']:
   p=root/case['name'];values={}
   with h5py.File(p/'numeric.h5') as f:
    tr=f['episode/transition'];dg=tr['dagger']
    for name in ['control_source','expert_label_valid','switch_clean','u_expert','actual_applied']:values[name]=dg[name][:]
    for name in ['step_id','time_before_s','time_after_s','target_after_rad']:values[name]=tr[name][:]
    values['native_complete']=tr['native_success_diagnostic/complete'][:]
    for when in ['before','after']:values['joint_position_'+when]=tr[f'diagnostics_{when}/joint_position_rad'][:]
   target=out/p.relative_to(ROOT)/'authority_inputs.npz';np.savez_compressed(target,**values)
   assert np.array_equal(values['u_expert'][values['expert_label_valid'].astype(bool)],values['actual_applied'][values['expert_label_valid'].astype(bool)])
for p in (parent/'audit_v2').glob('*'):
 if p.is_file():copy(p)
root=parent/'learning_data_attempt01';assert read(root/'project_exit.json')['children_reaped']
for p in root.rglob('*'):
 if p.is_file() and not p.is_symlink() and p.suffix in ['.json','.log']:copy(p)
geo=ROOT/'sensor_geometry_cache_r03_v1'
for p in geo.glob('*.json'):copy(p)
for name in ['r03_data_transition.json','frozen_rear_experiment.json','frozen_rear_jobs.json']:copy(ROOT/name)
for variant in ['new','old']:
 for role in 'AB':
  root=ROOT/f'r03_frozen_{variant}_{role}_attempt01'
  for name in ['registration.json','session.json','sensor_geometry_continuation.json','sensor_training_cache_override.json','matched_offline_planning.json','frozen_rear_gate.json',f'{role}/continuation.json']:
   if (root/name).exists():copy(root/name)
for name in ['prepare_frozen_rear.py','extend_sensor_cache_r03.py','install_frozen_sensor_cache.py','audit_r03_collection.py','audit_r03_collection_v2.py','advance_r03_data.py','audit_frozen_rear.py','prepare_frozen_rear_eval.py','audit_frozen_rear_eval.py','advance_frozen_rear_training.py','publish_r03_learning.py','startup_guard_r03_collection_v2.py','retry_r03_startup.py']:
 shutil.copy2(ROOT/'staging'/name,out/'reproduction_scripts'/name)
summary="""## 2026-12-04 晚段纠偏16机会闭合，冻结前端的等更新后端对照启动

新训练291203116–123两角色16机会均合法完整、最终技术未知0；A实际专家救回4/8、B1/8，无未接管成功。5个成功后缀共535合法标签，实际切换后两拍屏蔽通过，进入共同92训练/6验证。不是自主5/16。A前两次动作前环境构造挂起保留并回收，第三次成功；B一次。首个守护脚本因命令中的job名称与run名称不同拒绝操作，修正身份核验后321秒回收attempt01，比登记300秒多21秒；attempt02按300秒回收。底层原因未知。audit_v2修正首版把run_started误当episode准入及把跨度误称并集；4owner认证并集1181.664秒，非GPU小时。缺初态配对文件，不声称逐值一致。

535个真实晚段标签与完整因果前缀准入；98源视觉缓存完成，传感几何93源SHA完全复用、5条完整历史新建，归一化保持。代码新增显式仅训练缓存扩展，部署的前端checkpoint与前后端传感配置保持一致；不伪改旧checkpoint。35聚焦检查通过，真实旧84到93缓存扩展CPU检查通过。完整新历史nominal和CUDA后端门禁随后执行，门禁的两次更新不计正式训练。

已预登记A/B×新92池/旧87池四组，各1979成功optimizer步，固定同一R02前端与原后端父本、常量1e-4、新优化器；共同完整episode组边界在训练前选定。新池停止epoch15/group80，旧池epoch16/group24，不把不同epoch数冒充等曝光。新数据两组已并行启动缓存与训练流水，后接各自旧池对照，总GPU owner最多2。全部前端本变体0更新，DDIM16、A H24/K6、B真正H12/K3和原动作语义保持。此时尚无本对照自主结果，目标80–90%未实现；最终32未打开。

"""
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
 p=PROJECT/name
 if summary.splitlines()[0] not in p.read_text():p.write_text(summary+p.read_text())
for p in [PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md',out/'README.md']:
 if summary.splitlines()[0] not in p.read_text():p.write_text((summary+p.read_text() if p.name=='README.md' else p.read_text()+'\n'+summary).rstrip()+'\n')
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json']
assert max(x['bytes'] for x in files)<16*2**20
atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)))
print(json.dumps(dict(files=len(files),bytes=sum(x['bytes'] for x in files))))
