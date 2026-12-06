"""Publish actual frozen-input training receipts; raw caches and models remain local."""
import argparse,gzip,hashlib,json,time
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import export_evaluation
p=argparse.ArgumentParser();p.add_argument('phase',choices=['launch','training','complete']);a=p.parse_args()
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01';receipts=[]
def copy(source):
 if not source.is_file() or source.is_symlink() or source.suffix not in ('.json','.jsonl','.py','.log','.csv','.md'):return
 payload=source.read_bytes();assert len(payload)<16*2**20
 dest=out/source.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True)
 if source.suffix in ('.log','.jsonl'):dest=dest.with_suffix(dest.suffix+'.gz');dest.write_bytes(gzip.compress(payload,mtime=0))
 else:dest.write_bytes(payload.replace(b'\r\n',b'\n') if source.suffix=='.csv' else payload)
 receipts.append(dict(source=str(source),source_snapshot_sha256=hashlib.sha256(payload).hexdigest(),published=str(dest.relative_to(out)),published_sha256=sha256(dest),snapshot_utc=time.time(),transformation='CSV newline normalization only' if source.suffix=='.csv' else 'identity or gzip'))
for folder in [ROOT/'staging/frontend_adapt12501']+[ROOT/f'frontend_adapt12501_local_{r}_e60_attempt01' for r in 'AB']:
 for path in sorted(folder.rglob('*')):copy(path)
for pattern in ['frontend_adapt12501*.json','development_matrix_v9.*']:
 for path in sorted(ROOT.glob(pattern)):copy(path)
for path in sorted((ROOT/'staging').glob('frontend_adapt12501*.log')):copy(path)
summary='## 2026-12-04 同125池前端适配与匹配局部学习'+{'launch':'启动','training':'完成，自主开发进行中','complete':'及完整自主开发闭合'}[a.phase]+'\n\n'
decision=read(ROOT/'frontend_adapt12501_learning_decision.json');assert decision['proceed']
summary+='依据冻结输入缓存整轮完整自主结果，选择一项有界完整策略适配：同125训练/6验证、原26165实际执行标签与mask、原affine；A原前端EMA继续8遍、B真正H12原EMA继续8遍，预算各504optimizer/EMA更新、1000轨迹访问，实际完成另据回执，固定milestone_epoch_8.pt。A保持q_reached与几何监督，B保持u_expert；不新增采集或未执行建议。\n\n'
summary+='每角色随后重新生成全部131条匹配nominal历史，原后端全部冻结，中心局部MLP共同初始化、单位loss权重、60遍/10852更新。显式冻结197输入缓存仅用于局部训练，部署运行完整控制器；与上一同125单位权重缓存参照比较。前端变化和匹配后端学习合为一项完整策略改动，不称隔离前端因果实验。A H24/K6、B H12/K3，DDIM16、修复估计与原执行器保持。\n\n'
if a.phase=='launch':
 tr=read(ROOT/'frontend_adapt12501_local_learning_transition01.json');assert len(tr['learning'])==2
 summary+='两路真实学习已启动，正式实际更新按回执报告。仅复用未变接口验收；新后端真实历史CUDA加载/两次丢弃短学习在局部正式更新前。前端504更新与匹配缓存耗时尚待本次吞吐，暂估全链学习30–60分钟、32完整自主开发另15–25分钟，非完成保证。最终32仍封存。\n\n'
else:
 d=read(ROOT/'frontend_adapt12501_local_training_complete.json');assert d['complete']
 for row in d['rows']:
  summary+=f"{row['role']}前端8遍/{row['actual_frontend_updates']}optimizer及{row['actual_frontend_ema_updates']}EMA更新；局部60遍/{row['actual_adapter_updates']}实际更新，正梯度{row['positive_gradient_optimizer_updates']}、零梯度{row['zero_gradient_optimizer_updates']}，原后端全部逐值冻结。前端SHA {row['frontend_sha256']}，后端SHA {row['backend_sha256']}。"
 summary+=f"两训练owner全部回收，覆盖总墙钟{d['owner_union_s']/60:.3f}分钟，含前端学习、匹配缓存、加载/门禁/验证与等待，非GPU小时。\n\n"
if a.phase=='complete':
 d=read(ROOT/'frontend_adapt12501_local_audit_v1/summary.json');assert d['complete'] and d['all_attempts_reaped']
 for role in 'AB':
  for root in sorted(ROOT.glob(f'frontend_adapt12501_local_eval_{role}_e60_attempt*')):
   assert read(root/'project_exit.json')['children_reaped'];export_evaluation(root,out/root.relative_to(ROOT))
 for path in (ROOT/'frontend_adapt12501_local_audit_v1').glob('*'):copy(path)
 for row in d['cohorts']:summary+=f"{row['role']} {row['cohort']}严格{row['confirmed_success']}/8、合法{row['legal_complete']}、非法{row['illegal']}、未知{row['technical_unknown']}；"
 summary+='均为已打开开发，不是独立终测。\n\n'
 for row in d['timing']:
  if row['phase']=='all':
   t=row['observation_to_next_observation_s'];summary+=f"{row['role']}完整暖态循环p50/p95 {t['p50']*1000:.2f}/{t['p95']*1000:.2f}ms。"
 summary+=f"开发owner覆盖总墙钟{d['owner_union_s']/60:.3f}分钟，全部回收。\n\n"
 for row in d['summaries']:summary+=f"{row['role']}失败阶段{row['failures']}；配对{row['paired']}。\n\n"
fit_path=ROOT/'frontend_adapt12501_trained_fit_cpu.json'
if a.phase=='complete' and fit_path.exists():
 fit=read(fit_path);assert fit['complete']
 summary+='全131历史条件拟合使用各自前端匹配nominal，不把新计划输入旧完整策略；实际观测、标签、mask、估计几何一致，拟合误差与完整自主结果分开。\n\n'
summary+='仿真前端A10/B20Hz、反馈/动作60Hz、物理120Hz，墙钟未达到60Hz实时。最终291203200–231仍封存，80–90%未实现，新基线取消。原正式A/B及全部候选/数据/失败保留，上传源码、轻量数值及实际更新回执；权重/RGB-D/HDF5/视频/缓存留本机。\n\n'
for path in [PROJECT/'AGENTS.md',PROJECT/'research_docs/SESSION_HANDOFF.md',PROJECT/'research_docs/CHANGELOG.md',out/'README.md']:
 if summary.splitlines()[0] not in path.read_text():path.write_text(summary+path.read_text())
path=PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md'
if summary.splitlines()[0] not in path.read_text():path.write_text((path.read_text().rstrip()+'\n\n'+summary).rstrip()+'\n')
atomic_json(out/f'frontend_adapt12501_{a.phase}_copy_receipts.json',receipts)
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p!=out/'manifest.json'];assert max(x['bytes'] for x in files)<16*2**20
atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)))
print(json.dumps(dict(phase=a.phase,files=len(files),copied=len(receipts))))
