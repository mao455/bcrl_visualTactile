"""Closed correction evidence and running learned-geometry continuation registration."""
import gzip,json,shutil
import h5py,numpy as np
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import export_evaluation
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01';parent=ROOT/'correction_round02_attempt01'
audit=read(parent/'audit/summary.json');assert audit['admitted_corrections']==9 and audit['admitted_ticks']==973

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
for p in (parent/'audit').glob('*'):
 if p.is_file():copy(p)
root=parent/'learning_data_attempt01';assert read(root/'project_exit.json')['children_reaped']
for p in root.rglob('*'):
 if p.is_file() and not p.is_symlink() and p.suffix in ['.json','.log']:copy(p)
geo=ROOT/'sensor_geometry_cache_r02_v1'
for p in geo.glob('*.json'):copy(p)
for name in ['r02_data_transition.json','r02_learning_installation.json','r02_exposure_live.json']:copy(ROOT/name)
for role in 'AB':
 root=ROOT/f'correction_r02_{role}_e60_attempt01'
 for name in ['registration.json','session.json','full_trajectory_batch.json','frontend_sensor_geometry.json','sensor_geometry_continuation.json','matched_offline_planning.json','geometry_continuation_gate.json','gate.json',f'{role}/continuation.json',f'{role}/training/configuration.json',f'{role}/training/frontend_geometry_continuation.json']:
  if (root/name).exists():copy(root/name)
for name in ['prepare_r02_learning.py','extend_sensor_cache_r02.py','install_r02_learning.py','audit_r02_collection.py','advance_r02_data.py','audit_r02_front_exposure.py','audit_r02_rear.py','prepare_r02_eval.py','audit_r02_eval.py','audit_r02_online_geometry.py','audit_r02_training.py','publish_r02_learning.py']:
 shutil.copy2(ROOT/'staging'/name,out/'reproduction_scripts'/name)
summary='''## 2026-12-03 第二轮纠偏16机会闭合，保留几何分支的完整续训启动

新训练291203108–115两角色16机会全部合法完整、最终未知0。A专家救回3/8，B6/8，无未接管成功；9成功后缀共973合法标签，另366个失败后缀合法标签原样保留但不准入。不是自主9/16。首次两worker源根目录登记错误均在run_started/动作前退出，独立attempt02修正后完成，4尝试全回收。两role成功采集owner并集628.27秒；原始初态配对文件未输出，不声称初态逐值相同。

原78加9形成共同87训练/6验证；原动作、本体、52几何归一化保持。93源视觉缓存完成，几何84源逐值复用、9新完整历史重建，共29499帧；9新源最长失锁4拍，未触发候选重初始化，当前训练仍使用原估计器。真实A328帧/B340帧新纠偏GPU门禁：完整父参数、条件、DDIM输出与随机流相同，各2次有限非零梯度更新仅门禁，正式训练重载父本并排除这2步。35项针对性检查通过。

23:35 A H24/K6、B真正H12/K3并行完整续训：各前端60轮/2640更新预算，随后新SHA和K的16锚点批量nominal缓存、学习后端60轮。全部已学几何分支继承，原动作/损失/归一化保持。6/60轮后估计北京时间12月4日01:10–01:45完成学习，非保证且不含后续完整自主评估；当前未完结，不把训练检查写成成功率提升。最终32仍未打开，正式旧A/B和全部失败保持。

'''
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
 p=PROJECT/name
 if summary.splitlines()[0] not in p.read_text():p.write_text(summary+p.read_text())
for p in [PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md',out/'README.md']:
 if summary.splitlines()[0] not in p.read_text():p.write_text((summary+p.read_text() if p.name=='README.md' else p.read_text()+'\n'+summary).rstrip()+'\n')
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json']
assert max(x['bytes'] for x in files)<16*2**20
atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)))
print(json.dumps(dict(files=len(files),bytes=sum(x['bytes'] for x in files))))
