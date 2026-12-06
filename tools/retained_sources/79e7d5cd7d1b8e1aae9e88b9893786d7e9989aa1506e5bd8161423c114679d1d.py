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
for folder in [ROOT/'staging/frozen_feature_training01']+[ROOT/f'frozen_feature_training01_local_{r}_e60_attempt01' for r in 'AB']:
 for path in sorted(folder.rglob('*')):copy(path)
for pattern in ['frozen_feature_training01*.json','development_matrix_v8.*']:
 for path in sorted(ROOT.glob(pattern)):copy(path)
for path in sorted((ROOT/'staging').glob('frozen_feature_training01*.log')):copy(path)
summary='## 2026-12-04 冻结局部输入缓存整轮对照'+{'launch':'启动','training':'学习完成，自主开发进行中','complete':'学习与完整自主开发闭合'}[a.phase]+'\n\n'
decision=read(ROOT/'frozen_feature_training01_learning_decision.json');assert decision['proceed']
summary+='依据上一完整自主结果登记一次训练执行对照：同125训练/6验证、26165实际执行标签、18242中心门正值、原完整父本与共同初始化、单位loss权重、60完整轮/10852更新。参照为已闭合的125池单位权重模型；不将上一4倍后缀加权与缓存计算混为同一变化。A H24/K6、B真正H12/K3，DDIM16及执行器保持。\n\n'
summary+='仅训练时将冻结父本在每条完整因果历史上的197维局部输入、29维raw与实测门缓存一次；每个更新重新计算可训练MLP，验证和部署仍走完整控制器。每源与分组FP32算术不同，已通过四真实历史、各6次丢弃CUDA更新门禁，不能称逐值等价。生产选项默认关闭，无热改；源数据/原缓存不写入。\n\n'
if a.phase=='launch':
 tr=read(ROOT/'frozen_feature_training01_local_learning_transition01.json');assert len(tr['learning'])==2
 summary+='两路有限学习已启动，真实CUDA加载/临时短学习在正式更新前。尚无本次完整训练提速或自主收益结论；按既往同负载完整学习约16分钟估计，是否缩短以实测为准，随后32自主开发约15–25分钟。\n\n'
else:
 d=read(ROOT/'frozen_feature_training01_local_training_complete.json');assert d['complete']
 for row in d['rows']:
  summary+=f"{row['role']}60完整轮/{row['actual_adapter_updates']}实际更新，正梯度{row['positive_gradient_optimizer_updates']}、零梯度{row['zero_gradient_optimizer_updates']}，后端SHA {row['backend_sha256']}；冻结输入缓存{row['cache_train_sources']}历史/{row['cache_frames']}拍，建缓存{row['frozen_feature_build_s']:.3f}秒。"
 t=d['whole_run_timing_comparison'];summary+=f"两训练owner已回收，覆盖的总墙钟{d['owner_union_s']/60:.3f}分钟；同125池原执行{t['reference_owner_union_s']/60:.3f}分钟，观测比值{t['observed_ratio']:.3f}。包括准备、门禁、缓存、验证、存盘与等待，不是GPU小时；共享机器不同时段，非单项隔离测速。\n\n"
if a.phase=='complete':
 d=read(ROOT/'frozen_feature_training01_local_audit_v1/summary.json');assert d['complete'] and d['all_attempts_reaped']
 for role in 'AB':
  for root in sorted(ROOT.glob(f'frozen_feature_training01_local_eval_{role}_e60_attempt*')):
   assert read(root/'project_exit.json')['children_reaped'];export_evaluation(root,out/root.relative_to(ROOT))
 for path in (ROOT/'frozen_feature_training01_local_audit_v1').glob('*'):copy(path)
 for row in d['cohorts']:summary+=f"{row['role']} {row['cohort']}严格{row['confirmed_success']}/8、合法{row['legal_complete']}、非法{row['illegal']}、未知{row['technical_unknown']}；"
 summary+='均为已打开开发，不是独立终测。\n\n'
 for row in d['timing']:
  if row['phase']=='all':
   t=row['observation_to_next_observation_s'];summary+=f"{row['role']}完整暖态循环p50/p95 {t['p50']*1000:.2f}/{t['p95']*1000:.2f}ms。"
 summary+=f"开发owner覆盖总墙钟{d['owner_union_s']/60:.3f}分钟，全部回收。\n\n"
 for row in d['summaries']:summary+=f"{row['role']}失败阶段{row['failures']}；配对{row['paired']}。\n\n"
if a.phase=='complete':
 fit=read(ROOT/'frozen_feature_training01_trained_fit_cpu.json');assert fit['complete']
 for role in 'AB':
  values=[x for x in fit['command_comparisons'] if x['role']==role]
  summary+=f"{role}全131历史条件命令对原执行最大差{max(x['max_abs_rad'] for x in values):.6g}rad，远区零门命令逐值保持。"
 summary+='这是冻结输入计算的数值对照；完整自主结果另列，不据微小数值差或训练提速推断控制收益。\n\n'
summary+='仿真前端A10/B20Hz、反馈/动作60Hz、物理120Hz，墙钟未达到60Hz实时。最终291203200–231仍封存，80–90%未实现，新基线取消。原正式A/B及全部候选/数据/失败保留，上传源码、轻量数值及实际更新回执；权重/RGB-D/HDF5/视频/缓存留本机。\n\n'
for path in [PROJECT/'AGENTS.md',PROJECT/'research_docs/SESSION_HANDOFF.md',PROJECT/'research_docs/CHANGELOG.md',out/'README.md']:
 if summary.splitlines()[0] not in path.read_text():path.write_text(summary+path.read_text())
path=PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md'
if summary.splitlines()[0] not in path.read_text():path.write_text((path.read_text().rstrip()+'\n\n'+summary).rstrip()+'\n')
atomic_json(out/f'frozen_feature_training01_{a.phase}_copy_receipts.json',receipts)
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p!=out/'manifest.json'];assert max(x['bytes'] for x in files)<16*2**20
atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)))
print(json.dumps(dict(phase=a.phase,files=len(files),copied=len(receipts))))
