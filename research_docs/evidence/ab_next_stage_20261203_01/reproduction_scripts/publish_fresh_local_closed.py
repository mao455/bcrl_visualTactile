"""Publish audited fresh development, preserve refused initial states, and register R04."""
import gzip,json,shutil
from pathlib import Path
import h5py,numpy as np
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import export_evaluation
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01';root=ROOT/'fresh_local_development_20261204_01';receipts=[]
audit=read(root/'audit_v1/summary.json');assert audit['complete'] and audit['all_attempts_reaped']
def copy(p,target=None):
 target=target or out/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True)
 assert p.stat().st_size<16*2**20
 if p.suffix in ['.log','.jsonl']:
  target=target.with_suffix(target.suffix+'.gz')
  with p.open('rb') as src,target.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as dst:shutil.copyfileobj(src,dst)
 else:shutil.copy2(p,target)
 receipts.append(dict(source=str(p),source_sha256=sha256(p),published=str(target.relative_to(out)),published_sha256=sha256(target)))
for item in read(root/'transition.json')['attempts']:
 p=Path(item['root']);assert read(p/'project_exit.json')['children_reaped'];export_evaluation(p,out/p.relative_to(ROOT))
 for c in read(p/'plan.json')['cases']:
  case=p/c['name'];result=read(case/'result.json')
  if not result.get('legal'):continue
  values={}
  with h5py.File(case/'numeric.h5') as f:
   tr=f['episode/transition']
   for name in ['step_id','time_before_s','time_after_s','target_after_rad','expert_shadow_command']:values[name]=tr[name][:]
   values['native_complete']=tr['native_success_diagnostic/complete'][:]
   for when in ['before','after']:values['joint_position_'+when]=tr[f'diagnostics_{when}/joint_position_rad'][:]
  assert not values['expert_shadow_command'].any()
  np.savez_compressed(out/case.relative_to(ROOT)/'authority_inputs.npz',**values)
for p in (root/'audit_v1').glob('*'):
 if p.is_file():copy(p)
for name in ['transition.json','local_online_geometry_audit.json']:copy(root/name)
for name in ['local_alignment_screen_replay.json','correction_round04_selection.json']:copy(ROOT/name)
collection=ROOT/'correction_round04_attempt01'
for name in ['registration.json','training_expansion_registry.json','dispatch.json']:copy(collection/name)
for item in read(collection/'transition.json')['attempts']:
 for name in ['plan.json','session.json']:copy(Path(item['root'])/name)
for name in ['audit_fresh_local_development.py','audit_fresh_local_online_geometry.py','replay_local_alignment_screens.py','prepare_r04_collection.py','run_r04_collection.py','publish_fresh_local_closed.py']:copy(ROOT/'staging'/name,out/'reproduction_scripts'/name)
summary='''## 2026-12-04 新8开发复核闭合，未入门对准纠偏32机会启动

新开发291204000–007：A父本/局部头、B父本/局部头均0/8；各7合法完整失败、1动作前碰撞拒绝（003），0技术未知，四owner均回收。实际28合法回合、4非法机会，不替换初态、不重跑物理失败。每角色7合法配对全部同败，bootstrap[0,0]为退化，保守95%界±46.528pp，不证明等效。16可观测初态对11逐值相同、16在1e-5内，不是隐藏状态精确重放。owner并集16.438分钟，非GPU小时。

A父本/局部头持稳/60mm/15mm/首子目标分别5/4/0/0、6/5/0/0；B分别5/5/3/2、6/6/3/0。局部头暖态完整循环p50/p95 A178.22/309.36ms、B186.35/306.47ms，未达60Hz墙钟实时。局部头近60mm位置P95 A0.694/B0.646mm，全程失锁与大旋转误差另列，不用近孔统计掩盖远段问题。

真实开发历史离线重放表明，既有held12、未曾进入15mm且对准停滞的自适应屏幕覆盖新开发A5/B4失败；35mm屏幕漏掉多数A失败。覆盖不证明专家可救。新训练291204100–115已登记A/B各16机会，03:20两路启动，使用局部60轮完整pair、同一既有alignment/never-entered屏幕、36拍进展窗口、两次因果确认，无固定时刻回退。真值仅采集触发/诊断；实际交权后两拍排除，只有成功且实际执行的专家后缀可准入。此时采集未闭合、未启动新训练。

若得到有效新标签，按预登记从同一原冻结完整父本新建局部头，在原92加成功新后缀上固定60完整轮；前端和原后端冻结。上轮同类两组完整学习实测24.225分钟（含缓存/门禁/等待），下一轮预计采集闭合后约35–60分钟完成数据准备与训练，完整开发另约10–20分钟，随标签数量/资源/启动情况更新，非保证。最多2GPU owner，CPU审计/缓存准备与允许的GPU任务并行。

最终291203200–231仍未打开，80–90%研究目标未实现。原正式A/B、全部中间pair和失败保留；上传轻量数值/更新回执/代码，大权重、HDF5、RGB-D、视频与缓存仍留本机。\n\n'''
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
 p=PROJECT/name
 if summary.splitlines()[0] not in p.read_text():p.write_text(summary+p.read_text())
for p in [PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md',out/'README.md']:
 if summary.splitlines()[0] not in p.read_text():p.write_text((summary+p.read_text() if p.name=='README.md' else p.read_text()+'\n'+summary).rstrip()+'\n')
atomic_json(out/'fresh_local_closed_copy_receipts.json',receipts)
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json']
assert max(x['bytes'] for x in files)<16*2**20
atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)))
print(json.dumps(dict(files=len(files),bytes=sum(x['bytes'] for x in files),copied=len(receipts))))
