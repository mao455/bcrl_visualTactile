"""Publish closed geometry learning and autonomous development evidence only."""
import gzip,json,shutil,subprocess
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import export_evaluation
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01'
training=read(ROOT/'front_geometry_training_complete.json')
audit=read(ROOT/'front_geometry_audit_v2/summary.json')
sensor=read(ROOT/'front_geometry_online_geometry_audit.json')
assert training['complete'] and all(x['opportunities']==8 for x in audit['summaries'])
receipts=[]
def copy(p,target=None):
 target=target or out/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True)
 assert p.stat().st_size<16*2**20,(p,p.stat().st_size)
 if p.suffix in ('.log','.jsonl'):
  target=target.with_suffix(target.suffix+'.gz')
  with p.open('rb') as src,target.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as dst:shutil.copyfileobj(src,dst)
 else:shutil.copy2(p,target)
 receipts.append(dict(source=str(p),source_sha256=sha256(p),published=str(target.relative_to(out)),published_sha256=sha256(target)))
for role in 'AB':
 parent=ROOT/f'front_geometry_{role}_e60_attempt01'
 assert read(parent/'project_exit.json')['children_reaped']
 for p in sorted(parent.rglob('*')):
  if p.is_file() and not p.is_symlink() and p.suffix in ('.json','.jsonl','.log','.png'):copy(p)
 for evaluation in sorted(ROOT.glob(f'front_geometry_eval_{role}_e60_attempt*')):
  assert read(evaluation/'project_exit.json')['children_reaped']
  export_evaluation(evaluation,out/evaluation.relative_to(ROOT))
for p in sorted((ROOT/'front_geometry_audit_v2').glob('*')):
 if p.is_file():copy(p)
for name in ['front_geometry_training_complete.json','front_geometry_front_exposure_final.json','front_geometry_rear_A_final_audit.json','front_geometry_rear_B_final_audit.json','front_geometry_selected_identity.json','front_geometry_online_geometry_audit.json','front_geometry_learning_to_eval.json','front_geometry_nominal_prefix_gate.json','front_geometry_nominal_prefix_followup.json','front_geometry_knockout_cpu.json','correction_round01_recovery01/untriggered_stage_audit.json','correction_round01_recovery01/alternative_screen_replay.json']:
 p=ROOT/name
 if p.exists():copy(p)
for name in ['audit_front_geometry_training.py','audit_front_geometry_rear.py','audit_front_geometry_exposure.py','audit_front_geometry_eval.py','audit_online_geometry.py','prepare_front_geometry_eval.py','advance_front_geometry_eval.py','status_front_geometry.py','probe_front_geometry_effect.py','replay_collection_screens.py','check_actual_nominal_prefix.py','publish_geometry_cycle.py']:
 copy(ROOT/'staging'/name,out/'reproduction_scripts'/name)
a,b=audit['summaries'];timing={x['role']:x for x in audit['timing'] if x['phase']=='all'}
lines=[]
for role,x in [('A',a),('B',b)]:
 t=timing[role]['observation_to_next_observation_s']
 lines.append(f"{role} {x['confirmed_success']}/8，合法完整{x['legal_complete']}/8、技术未知{x['technical_unknown']}、非法初态{x['illegal']}；阶段与失败详见episodes.csv，完整循环p50/p95为{1000*t['p50']:.2f}/{1000*t['p95']:.2f}ms。")
summary='## 2026-12-03 前端几何60轮完整学习与16自主开发闭合\n\n'
summary+=f"A H24/K6、B真正H12/K3，各前端60轮/2340更新、匹配新SHA缓存、后端60轮/7441更新。两学习owner已回收，并行认证墙钟并集{training['learning_owner_union_seconds']/60:.3f}分钟，非GPU小时；两组6新后缀1160合法tick在前后端各60不同有效更新，后端全17773合法tick恰60。固定前端末轮SHA仍为A 7b47a17a、B 143f4741，完整pair与归一化绑定见front_geometry_training_complete.json。\n\n"
summary+=' '.join(lines)+' 当前仅8个已打开开发family，不晋升为已达80–90%；真值仅评分，专家不参与自主动作。\n\n'
summary+=f"对纠偏60对照的16可观测初态，{audit['initial_exact']}逐值相同、{audit['initial_within_1e5']}在1e-5内；不声称隐藏物理状态精确重放。传感估计近60mm误差与丢失记录见front_geometry_online_geometry_audit.json。先前CPU与CUDA相同seed缓存前缀对比未控制相同噪声，保留失败回执，不能据此判缓存错误或宣称等价；同CUDA复核另行记录。\n\n"
summary+='完整原始数据与权重留本机，新增轻量数值、逐更新回执及代码发布大仓既有分支。最终291203200–231仍未打开，本轮继续；正式旧A/B保持。\n\n'
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
 p=PROJECT/name
 if summary.splitlines()[0] not in p.read_text():p.write_text(summary+p.read_text())
p=PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md'
if summary.splitlines()[0] not in p.read_text():p.write_text(p.read_text()+'\n'+summary)
p=out/'README.md'
if summary.splitlines()[0] not in p.read_text():p.write_text(summary+p.read_text())
atomic_json(out/'front_geometry_complete_copy_receipts.json',receipts)
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json']
atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)))
print(json.dumps(dict(copied=len(receipts),manifest_files=len(files),bytes=sum(x['bytes'] for x in files))))
