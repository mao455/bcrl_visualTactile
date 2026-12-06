"""Publish bounded actual-label weighting evidence; large source artifacts stay local."""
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
for folder in [ROOT/'staging/sensor_suffix_weight01',ROOT/'sensor_takeover01_feature_gpu_gate01']+[ROOT/f'sensor_suffix_weight01_local_{r}_e60_attempt01' for r in 'AB']:
 for path in sorted(folder.rglob('*')):copy(path)
for pattern in ['sensor_suffix_weight01*.json','sensor_takeover01_feature*.json','development_matrix_v7.*']:
 for path in sorted(ROOT.glob(pattern)):copy(path)
for path in sorted((ROOT/'staging').glob('sensor_suffix_weight01*.log')):copy(path)
for path in [ROOT/'staging/sensor_takeover01/prepare_feature_gpu_gate.py',ROOT/'staging/sensor_takeover01/feature_gpu_gate.py',ROOT/'staging/sensor_takeover01/feature_gpu_gate01.log']:copy(path)
summary='## 2026-12-04 同125池实际后缀加权'+{'launch':'对照启动','training':'60轮学习完成，自主开发进行中','complete':'学习与完整自主开发闭合'}[a.phase]+'\n\n'
summary+='上一单位权重125池A旧8/新8为0/8、0/8，B1/8、0/8；30合法完整、2碰撞拒绝、0技术未知，不晋升。A近60mm未入15mm失败7例、B4例，抓持前失败3/4例。该负结果是本次有界对照依据，不证明权重不足为原因。\n\n'
summary+='本次保持125训练/6验证、原26165实际执行标签、18242中心门正值、原完整冻结父本与共同初始化、中心MLP197→256→256→29、原affine/nominal/修复估计/DDIM16与执行器。只将7个逐SHA绑定的实际新后缀1182标签loss乘4，旧24983标签仍1；前缀/交接mask0。每遍loss权重质量29711不是标签数或曝光数，固定128拍优化窗口、60完整轮/10852更新及每拍60不同更新不变，无新增采集或建议overlay。A H24/K6、B真正H12/K3。\n\n'
if a.phase=='launch':
 transition=read(ROOT/'sensor_suffix_weight01_local_learning_transition01.json');assert len(transition['learning'])==2
 summary+='两学习owner已通过统一入口启动，正式前做真实新源CUDA加载/临时短学习；本条不声称学习完成或自主收益。50项聚焦回归通过、实际125源mask/权重/拒绝检查通过；安装前前轮和隔离CUDA owner全部回收，无热改。预计双路完整学习15–25分钟、32自主开发另15–25分钟，以实测更新。首登记调用误用系统Python缺h5py，在写入/学习/物理前失败，改用已核验venv后登记成功，原失败另存。\n\n'
else:
 d=read(ROOT/'sensor_suffix_weight01_local_training_complete.json');assert d['complete']
 for r in d['rows']:summary+=f"{r['role']}60完整轮/{r['actual_adapter_updates']}实际更新，正梯度{r['positive_gradient_optimizer_updates']}、零梯度{r['zero_gradient_optimizer_updates']}，后端SHA {r['backend_sha256']}。"
 summary+=f"训练owner并集{d['owner_union_s']/60:.3f}分钟，含加载/门禁/验证/等待，非GPU小时，全部回收。\n\n"
if a.phase=='complete':
 d=read(ROOT/'sensor_suffix_weight01_local_audit_v1/summary.json');assert d['complete']
 for role in 'AB':
  for root in sorted(ROOT.glob(f'sensor_suffix_weight01_local_eval_{role}_e60_attempt*')):
   assert read(root/'project_exit.json')['children_reaped'];export_evaluation(root,out/root.relative_to(ROOT))
 for path in (ROOT/'sensor_suffix_weight01_local_audit_v1').glob('*'):copy(path)
 for r in d['cohorts']:summary+=f"{r['role']} {r['cohort']}严格{r['confirmed_success']}/8、合法{r['legal_complete']}、非法{r['illegal']}、未知{r['technical_unknown']}；"
 summary+='均为已打开开发，不是独立终测。\n\n'
 for r in d['timing']:
  if r['phase']=='all':
   t=r['observation_to_next_observation_s'];summary+=f"{r['role']}完整暖态循环p50/p95 {t['p50']*1000:.2f}/{t['p95']*1000:.2f}ms。"
 summary+=f"开发owner并集{d['owner_union_s']/60:.3f}分钟，全部回收。\n\n"
 for row in d['summaries']:summary+=f"{row['role']}失败阶段{row['failures']}；同125池单位权重参照配对{row['paired']}。\n\n"
 summary+='加权后新后缀条件拟合改善，6验证没有普遍改善；离线拟合与完整自主收益分开报告。冻结输入缓存整轮比较仍待独立决定。\n\n'
summary+='冻结197输入缓存仅隔离候选：实际4条不等长历史×A/B、各6次丢弃临时CUDA更新，命令最大差1.1921e-7rad；参数最大差A1.56e-6/B3.99e-6，非逐值等价。局部更新含传输/同步A0.272→0.051秒、B0.235→0.048秒，另需建缓存0.971/0.751秒；排除整轮验证与准备，不称整轮加速。生产未安装，本次训练仍原冻结循环状态复用路径。\n\n'
summary+='仿真前端A10/B20Hz、反馈/动作60Hz、物理120Hz不代表墙钟实时。最终291203200–231仍封存，80–90%未实现，新基线取消。原正式A/B及全部候选/数据/失败保留，发布代码、轻量数值及实际回执；权重/RGB-D/HDF5/视频/缓存留本机。\n\n'
for path in [PROJECT/'AGENTS.md',PROJECT/'research_docs/SESSION_HANDOFF.md',PROJECT/'research_docs/CHANGELOG.md',out/'README.md']:
 if summary.splitlines()[0] not in path.read_text():path.write_text(summary+path.read_text())
path=PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md'
if summary.splitlines()[0] not in path.read_text():path.write_text((path.read_text().rstrip()+'\n\n'+summary).rstrip()+'\n')
atomic_json(out/f'sensor_suffix_weight01_{a.phase}_copy_receipts.json',receipts)
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p!=out/'manifest.json'];assert max(x['bytes'] for x in files)<16*2**20
atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)))
print(json.dumps(dict(phase=a.phase,files=len(files),copied=len(receipts))))
