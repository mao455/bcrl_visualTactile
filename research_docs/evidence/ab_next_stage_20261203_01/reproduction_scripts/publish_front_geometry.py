import gzip,json,shutil,time
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import export_evaluation
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01'
for role in 'AB':
    root=ROOT/f'graph_eval_{role}_e60_attempt01'
    assert read(root/'project_exit.json')['children_reaped']
    receipt=read(root/'denoiser_cuda_graph.json');assert receipt['student_actions_during_prime']==0
    export_evaluation(root,out/root.relative_to(ROOT))
    for n in ['denoiser_cuda_graph.json']:
        shutil.copy2(root/n,out/root.relative_to(ROOT)/n)
    gate=ROOT/f'front_geometry_{role}_e60_attempt01_gate02'
    assert read(gate/'project_complete.json')['stages']==1 and read(gate/'project_exit.json')['children_reaped']
    result=read(gate/'result.json')
    assert result['passed'] and result['initialization_cpu_and_cuda_rng_exact'] and len(result['new_history_parity'])==3
roots=[ROOT/'graph_audit_v2',ROOT/'sensor_geometry_cache_correction_v1']
roots+=sorted(ROOT.glob('front_geometry_*_e60_attempt01*'))
for root in roots:
    for p in sorted(root.rglob('*')):
        if not p.is_file() or p.is_symlink() or p.suffix not in ('.json','.csv','.log','.py'):continue
        dest=out/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True)
        if p.suffix=='.log':
            with p.open('rb') as src,dest.with_suffix('.log.gz').open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as dst:shutil.copyfileobj(src,dst)
        else:shutil.copy2(p,dest)
for name in ['audit_graph_eval.py','extend_sensor_cache.py','publish_front_geometry.py']:
    shutil.copy2(ROOT/'staging'/name,out/'reproduction_scripts'/name)
summary='''## 2026-12-03 graph完整自主对照闭合，前端传感几何学习已登记

同纠偏60完整权重，DDIM16 CUDA graph对照A0/8、B1/8（005），16合法完整、未知0。相对eager各1/8：A丢1；B胜1负1。16可观测初态均1e-5内，14逐值相同，物理独立执行不保证隐藏状态相同。完整观测到下一观测p50/p95为A145.40/265.32ms、B149.22/260.28ms；相对eager115.78/267.80、118.01/271.06ms没有端到端提速证据，不将离线predict约3–4%改善外推，也不能将独立物理结果归因graph。新学习不启用graph。

几何前端A H24/K6、B真正H12/K3各登记前端60轮和匹配后端60轮，回到与纠偏60相同父本、78训练/6验证、原30动作/本体归一化、DDIM16和原监督。仅新增真实RGB-D/FK/CAD估计52维到512规划条件的可学分支；零初始化末层保留原计划。后端按新前端SHA重建缓存并匹配学习。84估计缓存含78精确复用和6新历史重建，归一化仅78训练，全部6新历史在线重放逐值一致。

两组真实门禁已通过：原参数/归一化保持，初始化条件/计划/采样RNG一致；各2个一次性真实更新有有限非零分支梯度，严格重载计划一致，串行/dense/B2最大差不超过9.54e-7，未来和lane隔离、缺失/畸形拒绝通过。gate01仅检查CPU RNG，补充gate02修复并核验CPU及所有已初始化CUDA RNG保持；历史gate01保留。门禁更新不进入正式60轮、没有新物理回合。正式训练尚待启动，不能写成性能改善。

最终291203200–231仍未打开；正式旧A/B、旧数据和失败均保留。仅普通发布大仓feature/tight-state-foundation，第二仓不操作；本轮继续。

'''
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
    p=PROJECT/name;p.write_text(summary+p.read_text())
p=PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md';p.write_text(p.read_text()+'\n'+summary)
p=out/'README.md';p.write_text(summary+p.read_text())
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json']
assert len(files)==len({x['path'] for x in files})
atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)))
print(json.dumps(dict(files=len(files),bytes=sum(x['bytes'] for x in files))))
