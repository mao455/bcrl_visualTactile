"""Publish closed geometry learning and autonomous development evidence only."""
import gzip,json,shutil,subprocess
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import export_evaluation
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01'
training=read(ROOT/'dual_geometry_training_complete.json')
audit=read(ROOT/'dual_geometry_audit_v2/summary.json')
sensor=read(ROOT/'dual_geometry_online_geometry_audit.json')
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
 parent=ROOT/f'dual_geometry_{role}_rear60_attempt01'
 assert read(parent/'project_exit.json')['children_reaped']
 for p in sorted(parent.rglob('*')):
  if p.is_file() and not p.is_symlink() and p.suffix in ('.json','.jsonl','.log','.png'):copy(p)
 for evaluation in sorted(ROOT.glob(f'dual_geometry_eval_{role}_e60_attempt*')):
  assert read(evaluation/'project_exit.json')['children_reaped']
  export_evaluation(evaluation,out/evaluation.relative_to(ROOT))
for p in sorted((ROOT/'dual_geometry_audit_v2').glob('*')):
 if p.is_file():copy(p)
for name in ['dual_geometry_training_complete.json','dual_geometry_rear_A_final_audit.json','dual_geometry_rear_B_final_audit.json','dual_geometry_online_geometry_audit.json','dual_geometry_learning_to_eval.json','dual_geometry_nominal_prefix_gate.json','dual_geometry_nominal_prefix_followup.json','dual_geometry_knockout_cpu.json','correction_round01_recovery01/untriggered_stage_audit.json','correction_round01_recovery01/alternative_screen_replay.json']:
 p=ROOT/name
 if p.exists():copy(p)
for name in ['audit_dual_geometry_training.py','audit_dual_geometry_rear.py','audit_dual_geometry_eval.py','audit_dual_online_geometry.py','prepare_dual_geometry_eval.py','advance_dual_geometry_eval.py','replay_collection_screens.py','check_actual_nominal_prefix.py','publish_dual_geometry_cycle.py','retry_dual_startup.py','startup_guard_attempt.py']:
 copy(ROOT/'staging'/name,out/'reproduction_scripts'/name)
a,b=audit['summaries'];timing={x['role']:x for x in audit['timing'] if x['phase']=='all'}
lines=[]
for role,x in [('A',a),('B',b)]:
 t=timing[role]['observation_to_next_observation_s']
 lines.append(f"{role} {x['confirmed_success']}/8，合法完整{x['legal_complete']}/8、技术未知{x['technical_unknown']}、非法初态{x['illegal']}；阶段与失败详见episodes.csv，完整循环p50/p95为{1000*t['p50']:.2f}/{1000*t['p95']:.2f}ms。")
summary='## 2026-12-03 双几何后端60轮与16完整自主开发闭合\n\n'
summary+=f"A H24/K6、B真正H12/K3固定已有前端60轮和各自匹配缓存，从同一原后端父本分别训练60轮/7441更新；唯一新增当前52维传感估计几何反馈分支。训练owner全部回收，并行认证墙钟{training['owner_union_seconds']/60:.3f}分钟，非GPU小时。78训练/6验证、原动作/本体归一化保持，17773合法tick与1160新纠偏tick各60独立有效更新。前端本变体0更新；完整pair见dual_geometry_training_complete.json。\n\n"
summary+=' '.join(lines)+' 只用于已打开8开发family的研究选择，不是独立终测或80–90%达标证明。\n\n'
summary+=f"与同前端/同缓存/同后端父本的无反馈几何60轮对照，16组可观测初态中{audit['initial_exact']}组逐值相同，{audit['initial_within_1e5']}组在1e-5内；不声称隐藏状态精确重放。所有实际前后端几何条件、估计位姿、阶段与质量（除独立fit_s计时）逐拍一致；复用同拍估计的优化仍待独立GPU控制器门禁。技术尝试及物理失败均保留。\n\n"
summary+='完整原始HDF5/RGB-D/视频/权重留本机，轻量数值与代码发布大仓既有分支。最终291203200–231未打开，正式旧A/B保护，本轮继续。\n\n'
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
 p=PROJECT/name
 if summary.splitlines()[0] not in p.read_text():p.write_text(summary+p.read_text())
p=PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md'
if summary.splitlines()[0] not in p.read_text():p.write_text(p.read_text()+'\n'+summary)
p=out/'README.md'
if summary.splitlines()[0] not in p.read_text():p.write_text(summary+p.read_text())
atomic_json(out/'dual_geometry_complete_copy_receipts.json',receipts)
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json']
atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)))
print(json.dumps(dict(copied=len(receipts),manifest_files=len(files),bytes=sum(x['bytes'] for x in files))))
