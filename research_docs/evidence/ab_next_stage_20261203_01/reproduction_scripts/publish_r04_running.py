"""Publish closed R04 collection, preparation recovery, and started local learning."""
import gzip,json,shutil
from pathlib import Path
import h5py,numpy as np
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import export_evaluation
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01';parent=ROOT/'correction_round04_attempt01';receipts=[]
audit=read(parent/'audit_v1/summary.json');assert audit['complete'] and audit['all_attempts_reaped']
def copy(p,target=None):
 target=target or out/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);assert p.stat().st_size<16*2**20
 if p.suffix in ['.log','.jsonl']:
  target=target.with_suffix(target.suffix+'.gz')
  with p.open('rb') as src,target.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as dst:shutil.copyfileobj(src,dst)
 else:shutil.copy2(p,target)
 receipts.append(dict(source=str(p),source_sha256=sha256(p),published=str(target.relative_to(out)),published_sha256=sha256(target)))
for row in read(parent/'transition.json')['attempts']:
 root=Path(row['root']);assert read(root/'project_exit.json')['children_reaped'];export_evaluation(root,out/root.relative_to(ROOT))
 for c in read(root/'plan.json')['cases']:
  p=root/c['name'];r=read(p/'result.json')
  if not r['legal'] or not r['software_complete']:continue
  values={}
  with h5py.File(p/'numeric.h5') as f:
   tr=f['episode/transition'];dg=tr['dagger']
   for name in ['control_source','expert_label_valid','switch_clean','u_expert','actual_applied']:values[name]=dg[name][:]
   for name in ['step_id','time_before_s','time_after_s','target_after_rad']:values[name]=tr[name][:]
   values['native_complete']=tr['native_success_diagnostic/complete'][:]
   for when in ['before','after']:values['joint_position_'+when]=tr[f'diagnostics_{when}/joint_position_rad'][:]
  valid=values['expert_label_valid'].astype(bool);assert np.array_equal(values['u_expert'][valid],values['actual_applied'][valid])
  np.savez_compressed(out/p.relative_to(ROOT)/'authority_inputs.npz',**values)
for p in (parent/'audit_v1').glob('*'):
 if p.is_file():copy(p)
copy(parent/'transition.json')
for attempt in ['learning_data_attempt01','learning_data_attempt02']:
 root=parent/attempt;assert read(root/'project_exit.json')['children_reaped']
 for p in root.rglob('*'):
  if p.is_file() and not p.is_symlink() and p.suffix in ['.json','.log']:copy(p)
geo=ROOT/'sensor_geometry_cache_r04_v1';assert read(geo/'complete.json')['reconstructed']==18
for p in geo.glob('*.json'):copy(p)
for name in ['r04_production_installation.json','r04_data_recovery_registration.json','r04_learning_dispatcher_correction.json','local_feedback_r04_jobs.json']:copy(ROOT/name)
for p in ROOT.glob('r04_learning_transition*.json'):copy(p)
for role in 'AB':
 root=ROOT/f'local_feedback_r04_{role}_e60_attempt01';assert (root/'project_job_started.json').exists()
 for name in ['registration.json','session.json','matched_offline_planning.json','frozen_visual_io.json',f'{role}/continuation.json']:
  copy(root/name)
for p in (ROOT/'r04_sensor_reinitialize_pilot01').glob('*'):
 if p.is_file() and p.suffix in ['.json','.npz']:copy(p)
for p in parent.glob('partial_gate_coverage_*.json'):copy(p)
for name in ['audit_r04_collection.py','extend_sensor_cache_r04.py','prepare_local_feedback_r04.py','audit_local_feedback_r04_training.py','audit_local_feedback_r04_complete.py','prepare_local_feedback_r04_eval.py','advance_local_feedback_r04_eval.py','audit_local_feedback_r04_eval.py','advance_r04_learning.py','advance_r04_learning_v2.py','advance_r04_learning_v3.py','probe_r04_sensor_reinitialize.py','score_r04_sensor_reinitialize.py','publish_r04_running.py']:
 copy(ROOT/'staging'/name,out/'reproduction_scripts'/name)
copy(PROJECT/'tools/ab_correction_r04_learning.py',out/'reproduction_scripts/ab_correction_r04_learning.py')
for p in (ROOT/'staging/r04_data_failure_source').glob('*'):copy(p,out/'pre_recovery_sources'/p.name)
for name in ['r04_learning.log','r04_learning_v2.log','r04_sensor_reinitialize.log']:copy(ROOT/'staging'/name,out/'reproduction_logs'/name)
for name in ['prepare_final.py','run_final.py']:copy(ROOT/'staging/final_evaluation'/name,out/'staged_final_contract'/name)
summary='''## 2026-12-04 未入门对准纠偏32机会闭合，110池局部学习启动

新训练291204100–115两角色32机会全部合法完整，0技术未知、0非法初态、0启动重试。A13次交权全救回、1次未接管成功、2失败；B5次交权全救回、2次未接管成功、9失败。18个成功实际专家后缀共3141合法标签，交权后两拍屏蔽与专家实际应用目标核验通过；这是训练采集，不能称学生自主18/32。原92加18形成共同110训练/原6验证；两采集owner已回收，并集21.407分钟，非GPU小时。缺配对初态输出，不声称精确配对。

首个数据准备尝试因文本替换把87计数断言误写167而失败，实际A聚合110已生成，0模型更新。保留失败目录/源码/日志，独立attempt02修正后完成110/6聚合及视觉缓存；原动作/本体归一化不变。几何98源SHA原样复用、18新完整历史重建，原几何归一化不重算。等待派发器曾在启动科学子进程前修正进程argv身份检查，未重启任何物理机会。

A H24/K6、B真正H12/K3各自新局部头已启动固定60完整轮，DDIM16，仍从同一原完整父本初始化，前端与原后端冻结。新数据和实际更新总数变化，不是等更新因果对照。实际新后缀按门正值监督覆盖选取加载检查样本，全110训练人口不改变；零门标签单列，不能算作有效局部头曝光。后接两个已打开8家族开发集，各角色16机会，原独立32终测继续封存。此时训练/自主评估尚未闭合。

新A训练100实际389失锁拍，401合法后缀标签在线门全零；同传感帧离线重初始化一次使近60mm位置P95 111.253→0.607mm，108合法标签可进入局部门，未改原标签。对照104条件逐值不变。该候选仍隔离暂存，0新物理/0模型更新，没有自主收益结论，也未替换本次110池原估计。80–90%目标尚未实现；大权重/HDF5/RGB-D/视频仍留本机，上传代码与可复核数值证据。\n\n'''
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
 p=PROJECT/name
 if summary.splitlines()[0] not in p.read_text():p.write_text(summary+p.read_text())
for p in [PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md',out/'README.md']:
 if summary.splitlines()[0] not in p.read_text():p.write_text((summary+p.read_text() if p.name=='README.md' else p.read_text()+'\n'+summary).rstrip()+'\n')
atomic_json(out/'r04_running_copy_receipts.json',receipts)
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json']
atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)))
print(json.dumps(dict(files=len(files),bytes=sum(x['bytes'] for x in files),copied=len(receipts))))
