"""Publish closed R02 autonomous results and preregistered R03 late recovery work."""
import gzip,json,shutil
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import export_evaluation
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01'
audit=read(ROOT/'r02_audit_v2/summary.json')
assert all(x['legal_complete']==8 and x['confirmed_success']==0 for x in audit['summaries'])
receipts=[]
def copy(p,target=None):
 target=target or out/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True)
 assert p.stat().st_size<16*2**20
 if p.suffix in ('.log','.jsonl'):
  target=target.with_suffix(target.suffix+'.gz')
  with p.open('rb') as src,target.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as dst:shutil.copyfileobj(src,dst)
 else:shutil.copy2(p,target)
 receipts.append(dict(source=str(p),source_sha256=sha256(p),published=str(target.relative_to(out)),published_sha256=sha256(target)))
for role in 'AB':
 evaluation=ROOT/f'r02_eval_{role}_e60_attempt01'
 assert read(evaluation/'project_exit.json')['children_reaped']
 export_evaluation(evaluation,out/evaluation.relative_to(ROOT))
 for name in ['plan.json','session.json']:
  copy(ROOT/f'correction_round03_attempt01/collect_{role}_attempt01'/name)
for p in (ROOT/'r02_audit_v2').glob('*'):
 if p.is_file():copy(p)
for name in ['r02_online_geometry_audit.json','r02_post_subgoal_screen_replay.json','correction_round03_selection.json','correction_round03_attempt01/registration.json','correction_round03_attempt01/training_expansion_registry.json']:copy(ROOT/name)
for name in ['audit_r02_eval.py','audit_r02_online_geometry.py','replay_r02_post_subgoal.py','prepare_r03_collection.py','startup_guard_r03_collection.py','publish_r02_closed.py']:copy(ROOT/'staging'/name,out/'reproduction_scripts'/name)
summary='''## 2026-12-04 R02完整自主开发闭合，晚段纠偏采集进行中

第二轮完整学习固定末轮A H24/K6、B真正H12/K3各0/8严格成功，16/16合法完整、0技术未知、0非法初态，均未保留前双几何版本的2个成功。不晋升，不把训练拟合或专家救回当自主成功。A持稳/60mm/15mm/首子目标为5/5/2/2，B为8/7/5/4；过首子目标后失败A2/B4。当前16条近孔传感位置P95 A0.674/B0.657mm，未支持用此前失锁解释当前全部失败。

完整循环暖态墙钟p50/p95 A176.246/320.195ms、B199.658/314.082ms；训练与复用同时变化，不能归因局部复用或宣称整体加速。仿真前端A10Hz/B20Hz，后端反馈/动作60Hz、物理120Hz；不是墙钟实时。与上轮16组可观测初态8组逐值同、16组在1e-5内，非隐藏状态精确反事实。

依据实际失败阶段，第三轮在8个新训练family291203116–123登记A/B各8机会，使用既有post_subgoal触发和两次因果确认，无较早或固定时刻兜底。开发历史离线重放仅支持覆盖A2/B4，不证明专家可救。采集当前进行中，成功合法专家后缀才可准入；如取得有效标签，优先冻结当前前端的后端学习并做等更新旧87池对照。失锁重初始化继续暂存。最终291203200–231未打开，正式原A/B及完整数据/失败均保护，原始大载荷留本机。

'''
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
 p=PROJECT/name
 if summary.splitlines()[0] not in p.read_text():p.write_text(summary+p.read_text())
for p in [PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md',out/'README.md']:
 if summary.splitlines()[0] not in p.read_text():p.write_text((summary+p.read_text() if p.name=='README.md' else p.read_text()+'\n'+summary).rstrip()+'\n')
atomic_json(out/'r02_closed_copy_receipts.json',receipts)
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json']
assert max(x['bytes'] for x in files)<16*2**20
atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)))
print(json.dumps(dict(copied=len(receipts),files=len(files),bytes=sum(x['bytes'] for x in files))))
