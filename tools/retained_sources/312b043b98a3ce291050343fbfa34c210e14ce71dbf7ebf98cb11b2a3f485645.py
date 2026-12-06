import gzip,json,shutil
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import export_evaluation
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01'
for role in 'AB':
    root=ROOT/f'correction_r01_eval_{role}_e60_attempt01'
    assert read(root/'project_exit.json')['children_reaped']
    export_evaluation(root,out/root.relative_to(ROOT))
for root in [ROOT/'correction_r01_audit_v2',ROOT/'denoiser_graph_gate_attempt01',ROOT/'denoiser_graph_gate_attempt02']:
    assert root.name=='correction_r01_audit_v2' or read(root/'project_exit.json')['children_reaped']
    for p in sorted(root.rglob('*')):
        if not p.is_file() or p.is_symlink() or p.suffix not in ('.json','.csv','.log','.py'):continue
        dest=out/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True)
        if p.suffix=='.log':
            with p.open('rb') as src,dest.with_suffix('.log.gz').open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as dst:shutil.copyfileobj(src,dst)
        else:shutil.copy2(p,dest)
for name in ['publish_complete_training.py','publish_correction_results.py','prepare_graph_eval.py']:
    shutil.copy2(ROOT/'staging'/name,out/'reproduction_scripts'/name)
summary='''## 2026-12-03 完整纠偏学习与16自主开发闭合，不晋升

A H24/K6、B真正H12/K3各前端60轮/2340有效更新、后端60轮/7441更新；78训练/6验证、原30归一化与DDIM16保持。新前端SHA绑定新K缓存；6新后缀1160合法tick在每组前后端各60不同成功更新，后端全17773合法tick也恰60。A26/B35弃用尾步不计。12月3日20:20:31两学习owner均回收；包含首次中断的认证owner并集97.413分钟，跨度100.266分钟，恢复owner并集92.544分钟，非GPU小时。

新完整自主开发A/B各1/8（均004），16合法完整、技术未知0、碰撞拒绝0；相对本轮此前A2/8/B3/8无改善，不晋升。持稳/近60mm/15mm/首子目标：A7/5/3/3，B8/7/4/1；A有2例首子目标后失败，B有3例近60mm未进15mm和3例15mm未达首子目标。16可观测初态均在1e-5内，4逐值相同，不声称隐藏状态精确重放。完整观测到下一观测暖机后p50/p95：A115.78/267.80ms，B118.01/271.06ms；逻辑60Hz仍非墙钟实时。

实际DDIM16 CUDA graph门禁已完成：同真实训练历史、1/2lane、两角色计划与RNG逐值一致；完整predict中位仅约3–4%改善。首次gate因返回值解包错误在capture前失败，独立attempt02修复，失败和回收保留。完整graph自主对照正在运行，尚无端到端提速结论。下一学习方向为真实RGB-D/FK估计几何进入前端规划条件；新增6训练历史估计缓存正在构建。独立终测291203200–231仍未打开，正式旧A/B保留；本轮继续，仅普通发布大仓，第二仓不操作。

'''
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/CHANGELOG.md']:
    p=PROJECT/name;p.write_text(summary+p.read_text())
p=PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md';s=p.read_text()
s=s.replace('A H24/K6、B H12/K3各前端60轮和后端60轮正在并行学习，独立终测尚未打开。','A H24/K6、B H12/K3各前端60轮和后端60轮已完成；16完整自主开发各1/8，不晋升，独立终测尚未打开。')
s+='\n'+summary
s+='''固定权重：A前端SHA c1002fcd098e9d63a6d3473b367d662abc7d8766621fcec474027f5aafb0dd37，后端08de009176069bd03c07b74db453fd3a437fd83ed18585e87bd329887c64d444；B前端c4816626aaecd5607cb94a17bf755e6725d88c99b52664630fd49443e6a98e0e，后端6e50093b93ebf7928d6add83203cdad7debfab446c27cb32397987b5dfd1c1d3。绝对路径见correction_training_complete.json。两组固定最终轮，验证最优载荷另存。

A相对匹配H24后端8轮，配对胜1负2同成0同败5，差−12.5pp、保守95%[-69.26,55.34]pp；B相对真正H12前后端8轮，胜0负2同成1同败5，差−25pp、保守95%[-69.42,39.97]pp。仅8个已打开开发family，不外推总体。新纠偏数据和前后端更新共同变化，不单独归因数据；监督曝光是正权标签参与，不证明每标签非零梯度。

前端曝光由实际完成更新回执和原生窗口mask复核；后端用真实cache mask重放每轮随机deck及128tick更新边界，逐步对齐实际loss回执，并与最终RNG、episode_order、episode_counts、更新数、监督/历史tick核对。后端逐标签索引为审计重建，并非运行时独立逐标签日志。复现脚本在证据reproduction_scripts目录。首次失败和恢复均保留，当前完整学习已结束，原ETA由真实完成时间替代。
'''
p.write_text(s)
p=out/'README.md';s=p.read_text()
s=summary+s
p.write_text(s)
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json']
assert len(files)==len({x['path'] for x in files})
atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)))
print(json.dumps(dict(files=len(files),bytes=sum(x['bytes'] for x in files))))
