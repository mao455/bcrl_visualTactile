"""Publish completed center-gate learning, pending autonomy and bounded CPU probes."""
import gzip,json,shutil,time
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01';training=read(ROOT/'history_local_r04_training_complete.json');assert training['complete'];receipts=[]
def copy(p,target=None):
 target=target or out/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);assert p.stat().st_size<16*2**20
 if p.suffix in ['.log','.jsonl']:
  target=target.with_suffix(target.suffix+'.gz')
  with p.open('rb') as src,target.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as dst:shutil.copyfileobj(src,dst)
 else:shutil.copy2(p,target)
 receipts.append(dict(source=str(p),source_sha256=sha256(p),published=str(target.relative_to(out)),published_sha256=sha256(target)))
for role in 'AB':
 root=ROOT/f'history_local_r04_{role}_e60_attempt01';assert read(root/'project_exit.json')['children_reaped']
 for p in sorted(root.rglob('*')):
  if p.is_file() and not p.is_symlink() and p.suffix in ['.json','.jsonl','.log','.png']:copy(p)
 copy(ROOT/f'history_local_r04_{role}_final_audit.json')
for name in ['history_local_r04_training_complete.json','history_local_r04_fit_cpu.json','history_local_r04_fit_transition.json','shadow_prefix_support_registration.json','shadow_prefix_support_v1.json','shadow_prefix_teacher_replay_v1.json','development_matrix_v1.json','development_matrix_v1.csv','development_matrix_v1.md']:copy(ROOT/name)
for folder,destination in [('history_local','staged_history_local'),('history_local_learning','staged_history_local_learning'),('shadow_supervision','staged_shadow_supervision')]:
 for p in (ROOT/'staging'/folder).rglob('*'):
  if p.is_file() and p.suffix in ['.py','.json','.log']:copy(p,out/destination/p.relative_to(ROOT/'staging'/folder))
for name in ['audit_history_local_r04_fit.py','advance_history_fit_cpu.py','audit_shadow_prefix_support.py','build_development_matrix.py','publish_history_learning.py']:copy(ROOT/'staging'/name,out/'reproduction_scripts'/name)
for name in ['advance_history_fit_cpu.log','history_local_r04_fit_cpu.log','shadow_prefix_support_v1.log']:copy(ROOT/'staging'/name,out/'reproduction_logs'/name)
atomic_json(out/'history_local_r04_evaluation_launch_snapshot.json',dict(snapshot_utc=time.time(),transition=read(ROOT/'history_local_r04_eval_transition01.json'),scope='Actual mutable evaluation status captured; not completed outcomes'))
summary='## 2026-12-04 因果短历史60轮学习完成，32完整自主开发进行中\n\n'
for r in training['rows']:
 summary+=f"{r['role']}固定60完整轮/9311更新，正梯度{r['positive_gradient_optimizer_updates']}、零梯度{r['zero_gradient_optimizer_updates']}；22422实际执行专家标签及15766门正值标签各60不同更新，前端/原后端所有张量冻结，末轮SHA{r['backend_sha256']}。"
summary+=f"两训练owner06:28均已回收，认证并集{training['owner_union_s']/60:.3f}分钟，含加载/门禁/验证/等待，非GPU小时。32自主开发已自动接续，当前未闭合；此前学习预计06:29–06:33已被真实完成时刻替代，开发预计06:45–07:00，非保证。\n\n"
summary+='595帧真实CUDA门禁通过，新历史输入列获得梯度，分块与完整历史最终命令最大误差1.1921e-7rad，缓冲和state_only完整状态逐值一致，临时2步排除正式年龄。当前头为356→256→256→29，原197输入加实际过去1/6/12拍几何及存在标志；固定12拍缓冲、原core冻结；同中心门、同110训练/6验证、同原父本和初始化。A H24/K6、B真正H12/K3、DDIM16与原执行器保持。完整116历史CPU拟合也已完成，改善很小；不能冒充自主收益。\n\n'
summary+='并行CPU诊断：18条R04已准入训练历史有3765学生前缀拍，其中1360拍可靠中心门为正，尚无当前训练监督；近门学生前缀的手命令与记录专家建议余弦约0.37–0.40，合法专家后缀约0.67–0.70。18条完整教师循环流全部CPU重放通过，原生映射、延迟来源和原执行标签链核验通过；这些前缀建议从未执行，不证明实际可救，未作为实际专家动作入池。\n\n'
summary+='仅隔离暂存显式建议监督overlay与源码：保持116源观测/计划/原执行权属、6验证和全部已有标签，新增1360来源0的可靠门正值建议，23782总监督/17126门正值。真实CPU检查通过，动作界最大舍入1.49e-8rad；错误SHA/重复挂接/验证集污染拒绝。首CPU检查误将末维双界张量解包，失败保留，修正后通过；无正式训练/物理。若未来采用同60遍，预测9585更新，比9311多274，不能称等更新；是否执行等当前完整自主结果后决定。当前worker源码未热改。\n\n'
summary+='逐组开发矩阵保存全部已闭合条件与原权威审计SHA，旧8/新8反复用于开发，禁止跨变体合并为泛化成功率。80–90%未实现；最终291203200–231仍封存。源数据、正式A/B及所有候选失败保留；原始RGB-D/HDF5/视频/权重/缓存留本机，发布数值证据与代码。\n\n'
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
 p=PROJECT/name
 if summary.splitlines()[0] not in p.read_text():p.write_text(summary+p.read_text())
for p in [PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md',out/'README.md']:
 if summary.splitlines()[0] not in p.read_text():p.write_text((summary+p.read_text() if p.name=='README.md' else p.read_text()+'\n'+summary).rstrip()+'\n')
atomic_json(out/'history_learning_copy_receipts.json',receipts)
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json'];atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)));print(json.dumps(dict(copied=len(receipts),files=len(files),bytes=sum(x['bytes'] for x in files))))
