"""Curate actual preparation failures, complete reuse dependencies and recovery status."""
import gzip,json,shutil,time
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01';receipts=[]
def copy(p,target=None):
 target=target or out/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);assert p.stat().st_size<16*2**20
 if p.suffix in ['.log','.jsonl']:
  target=target.with_suffix(target.suffix+'.gz')
  with p.open('rb') as src,target.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as dst:shutil.copyfileobj(src,dst)
 else:shutil.copy2(p,target)
 receipts.append(dict(source=str(p),source_sha256=sha256(p),published=str(target.relative_to(out)),published_sha256=sha256(target)))
for role in 'AB':
 for attempt in (1,2):
  root=ROOT/f'reinitialized_local_r04_{role}_e60_attempt{attempt:02d}'
  assert read(root/'project_exit.json')['children_reaped']
  rear=root/role/'backend'/role/'training'
  assert not list(rear.glob('*.pt')) and not (rear/'loss.jsonl').exists()
  for p in root.rglob('*'):
   if not p.is_file() or p.is_symlink() or any(part in {'nominal','state_data','features'} for part in p.relative_to(root).parts):continue
   if p.suffix in {'.json','.log'}:copy(p)
 for name in ['registration.json','session.json','nominal_reuse.json','local_configuration_ready.json','local_feedback_gate.json']:
  p=ROOT/f'reinitialized_local_r04_{role}_e60_attempt03'/name
  if p.exists():copy(p)
for pattern in ['reinitialized_local_r04_recovery_registration*.json','reinitialized_local_r04_jobs*.json']:
 for p in ROOT.glob(pattern):copy(p)
for name in ['reinitialized_local_r04_learning_transition.json','reinitialized_local_r04_learning_transition02.json','reinitialized_local_r04_eval_transition02.json']:
 p=ROOT/name
 if p.exists():copy(p)
for p in (ROOT/'staging/rear_reinit_learning').rglob('*'):
 if p.is_file() and p.suffix in {'.py','.json'}:copy(p,out/'staged_rear_reinitialization_learning'/p.relative_to(ROOT/'staging/rear_reinit_learning'))
copy(Path(__file__),out/'reproduction_scripts'/Path(__file__).name)
for pattern in ['reinitialized_local_r04_learning_attempt0[12].log','reinitialized_local_r04_evaluation_attempt0[12].log','reinitialized_local_r04_prepare_attempt03.log']:
 for p in (ROOT/'staging').glob(pattern):copy(p,out/'reproduction_logs'/p.name)
now=time.time();snapshot=read(ROOT/'reinitialized_local_r04_learning_transition03.json')
atomic_json(out/'reinitialized_local_r04_recovery_launch_snapshot.json',dict(snapshot_utc=now,transition=snapshot,scope='Mutable owner status captured at publication; launch is not completion'))
summary='## 2026-12-04 匹配估计学习准备失败保留与第三次启动\n\n'
summary+='attempt01误拒绝已准备的空nominal目录，attempt02漏复用scales.json；两角色两次均在正式训练前失败，0正式更新、0物理回合，全部owner退出并回收。所有失败源码/日志保留，已有前端best.pt只是原权重软链，不是新训练产物。\n\n'
summary+='完整118文件依赖已逐SHA核对：116真实缓存、index.json与scales.json，另核前端、数据、动作归一化和H/K/DDIM身份；第三次使用新目录，未覆盖失败或原缓存。05:08两角色并行启动真实CUDA加载/短更新检查，继而固定60轮/9311更新与32开发机会。估计训练10–20分钟、后续开发15–25分钟，未测得整轮提速前不宣称倍数。训练为110/6同数据、原完整冻结父本、仅局部头学习；A H24/K6、B真正H12/K3。\n\n'
summary+='上一项同权重重初始化完整开发已闭合：A旧8/新8为0/8、0/8，B为2/8、1/8；30合法、2碰撞拒绝、0技术未知，没有晋升。最终32仍封存，80–90%目标仍未实现。大仓只发布源码、轻量数值、实际回执与失败证据；大权重和原始传感数据留本机。\n\n'
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
 p=PROJECT/name
 if summary.splitlines()[0] not in p.read_text():p.write_text(summary+p.read_text())
for p in [PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md',out/'README.md']:
 if summary.splitlines()[0] not in p.read_text():p.write_text((summary+p.read_text() if p.name=='README.md' else p.read_text()+'\n'+summary).rstrip()+'\n')
atomic_json(out/'reinitialized_local_r04_recovery_copy_receipts.json',receipts)
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json']
atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)))
print(json.dumps(dict(copied=len(receipts),files=len(files),bytes=sum(x['bytes'] for x in files))))
