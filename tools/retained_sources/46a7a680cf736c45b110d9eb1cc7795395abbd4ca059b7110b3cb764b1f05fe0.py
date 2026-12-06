"""Publish closed64 and an explicitly unfinished new learning snapshot."""
import gzip,json,shutil,time,datetime,zoneinfo
from pathlib import Path
import h5py,numpy as np
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import export_evaluation
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01';root=ROOT/'fresh_development16_20261204_01'
audit=read(root/'audit_v1/summary.json');assert audit['complete'] and audit['all_attempts_reaped'];receipts=[]
def copy(p,target=None):
 target=target or out/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True)
 assert p.stat().st_size<16*2**20 and not p.is_symlink()
 if p.suffix in ['.log','.jsonl']:
  data=p.read_bytes();target=target.with_suffix(target.suffix+'.gz')
  with target.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as dst:dst.write(data)
 else:shutil.copy2(p,target)
 receipts.append(dict(source=str(p),source_sha256=sha256(p),published=str(target.relative_to(out)),published_sha256=sha256(target)))
for item in read(root/'transition.json')['attempts']:
 p=Path(item['root']);assert read(p/'project_exit.json')['children_reaped'];export_evaluation(p,out/p.relative_to(ROOT))
 for c in read(p/'plan.json')['cases']:
  case=p/c['name'];result=read(case/'result.json') if (case/'result.json').exists() else {}
  if not result.get('legal') or not result.get('software_complete'):continue
  values={}
  with h5py.File(case/'numeric.h5') as f:
   tr=f['episode/transition']
   for name in ['step_id','time_before_s','time_after_s','target_after_rad','expert_shadow_command']:values[name]=tr[name][:]
   values['native_complete']=tr['native_success_diagnostic/complete'][:]
   for when in ['before','after']:values['joint_position_'+when]=tr[f'diagnostics_{when}/joint_position_rad'][:]
  assert not values['expert_shadow_command'].any();np.savez_compressed(out/case.relative_to(ROOT)/'authority_inputs.npz',**values)
for p in (root/'audit_v1').glob('*'):
 if p.is_file():copy(p)
for name in ['transition.json','dispatch.json','registration.json']:
 if (root/name).exists():copy(root/name)
for name in ['sensor_target_cpu_checks.json','sensor_target_installation.json','sensor_target_r04_learning_decision.json','sensor_target_r04_jobs_attempt01.json','recurrent_to_fresh16_transition01.json']:copy(ROOT/name)
for p in (ROOT/'sensor_aligned_targets_contract_v2').glob('*.json'):copy(p)
for name in ['build_sensor_target_learning','check_sensor_target_contract','install_sensor_target_learning','prepare_sensor_target_contract','publish_fresh16_sensor_learning']:
 for suffix in ['.py','.log']:
  p=ROOT/'staging'/(name+suffix)
  if p.exists():copy(p)
copy(ROOT/'staging/sensor_target_supervision.py')
copy(ROOT/'staging/sensor_target_regressions.log')
for p in (ROOT/'staging/sensor_target_learning').glob('*.py'):copy(p)
for role in 'AB':
 p=ROOT/f'sensor_target_r04_{role}_e60_attempt01'
 for name in ['registration.json','session.json','local_feedback_gate.json']:
  if (p/name).exists():copy(p/name)
title='## 2026-12-04 新16开发64机会闭合，传感一致监督学习启动'
summary=title+'\n\n'
for row in audit['summaries']:
 summary+=f"{row['key']}严格{row['confirmed_success']}/16、合法{row['legal_complete']}、非法{row['illegal']}、技术未知{row['technical_unknown']}。"
summary+='64唯一机会全部合法完整；7worker尝试含3次动作前300秒构造超时，分别B父本1次、B局部2次，失败保留、均按原最多3次规则恢复，未重跑物理失败。08:47全部回收，owner并集40.818分钟，含等待/失败非GPU小时。\n\n'
summary+='A候选对父本胜2负1，保守配对95%界[-32.72,41.88]pp；B胜2负0、保留父本唯一成功，界[-22.88,41.95]pp。仍未建立可靠晋升，80–90%未实现。A候选持稳15/近60mm12/15mm4/首子目标4，8例近孔未入15mm；B为11/11/8/7，5例未持稳、4例首子目标后失败。32可观测初态对26逐值同、32在1e-5内，不是隐藏状态反事实。新16为开发，本次打开后也不能称盲测。\n\n'
for t in audit['timing']:
 if t['phase']=='all':
  v=t['observation_to_next_observation_s'];summary+=f"{t['key']}完整暖态循环p50/p95 {1000*v['p50']:.2f}/{1000*v['p95']:.2f}ms；"
summary+='并发/启动等待时段不同，不从跨策略墙钟差推断单项优化效果。\n\n'
summary+='10:37启动两路传感一致监督对照：同110训练/6验证、中心门结构、原共同初始化、原冻结完整父本、60轮/9311更新；仅22422原mask拍的后端目标换成未执行的传感条件教师均值，去除新目标的随机动作延迟，15766门正值。原实际标签另保留、6验证目标保持、没有新增学生前缀监督。前端A H24/K6、B真正H12/K3、DDIM16、原动作/affine/估计器保持，部署没有专家或真值。目标来源与时序随机性两项明确改变，不能称新实际专家示范或救回。\n\n'
summary+='全部116真实历史CPU检查证实22422监督mask保持，其中22195目标逐拍发生变化，A/B原目标张量逐值相同；错误SHA/重复挂接/验证污染/传感身份/原标签漂移被拒绝。80项聚焦回归通过，源码在上轮owner全部回收后安装。真实595帧CUDA加载/临时短学习/命令及缓存核验属于正式训练前门禁，临时更新不计年龄。按近期同结构估计完整双路训练15–25分钟，后续32自主开发另15–25分钟，实际进度优先。此条不声称新学习或自主评估已完成。\n\n最终291203200–231继续封存；原正式A/B及所有数据/候选/失败保留。代码与轻量数值上传大仓，权重/RGB-D/HDF5/视频/缓存留本机。\n\n'
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md','research_docs/evidence/ab_next_stage_20261203_01/README.md']:
 p=PROJECT/name
 if title not in p.read_text():p.write_text(summary+p.read_text())
p=PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md';text=p.read_text()
if title not in text:text+='\n'+summary
start=text.index('截至12月4日，连续局部记忆');end=text.index('截至目前的完整开发矩阵',start)
text=text[:start]+'''截至12月4日10:37，新16开发64机会已闭合：A父本1/16、候选2/16；B父本1/16、候选3/16，全部合法完整，技术未知0，另保留3次动作前启动超时。尚无可靠晋升，80–90%目标未实现。新16仅开发，最终32仍封存。\n\n两路传感一致监督学习已启动，同110/6、中心门结构、60轮/9311更新；训练后自动接续32已打开开发。预计完整学习15–25分钟、开发另15–25分钟，依实际完成回执更新；并非保证整项研究完成时刻。新基线已取消。\n\n'''+text[end:]
p.write_text(text.rstrip()+'\n')
atomic_json(out/'fresh16_sensor_learning_copy_receipts.json',receipts)
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json']
atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)))
print(json.dumps(dict(copied=len(receipts),files=len(files))))
