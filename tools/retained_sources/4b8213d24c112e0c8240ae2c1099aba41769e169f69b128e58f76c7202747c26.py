"""Publish a read-only live-training snapshot, ETA, and completed evidence."""
import datetime, hashlib, json, shutil, subprocess, time, zoneinfo
from pathlib import Path

project = Path('/home/CNS2025331827/docs/bc+rl_RSS')
root = project/'outputs/visuotactile/run/ab_next_stage_20261203_01'
evidence = project/'research_docs/evidence/ab_next_stage_20261203_01'
zone = zoneinfo.ZoneInfo('Asia/Shanghai')
read = lambda p: json.loads(p.read_text())
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
now = time.time()
rows = []
for role in 'AB':
    run = root/f'recurrent_local_r04_{role}_e60_attempt01'
    training = run/role/'backend'/role/'training'
    progress = read(training/'progress.json')
    validation = read(training/'validation.json')
    recent = [validation[i]['wall_s']-validation[i-1]['wall_s'] for i in range(max(1,len(validation)-5),len(validation))]
    status = read(run/'project_status.json')
    cmdline = Path(f"/proc/{status['pid']}/cmdline").read_bytes().replace(b'\0', b' ').decode()
    assert str(training) in cmdline and 'residual-train' in cmdline
    rows.append(dict(role=role,root=str(run),progress=progress,recent_epoch_seconds=recent,
                     worker_pid=status['pid'],worker_cmdline=cmdline,
                     point_estimate_finish_bjt=datetime.datetime.fromtimestamp(progress['utc']+progress['remaining_seconds_estimate'],zone).isoformat()))
    for name in ['local_feedback_gate.json','nominal_reuse.json']:
        target=evidence/run.relative_to(root)/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(run/name,target)
snapshot=dict(version='ab_live_parallel_training_eta_v1',snapshot_utc=now,
    snapshot_bjt=datetime.datetime.fromtimestamp(now,zone).isoformat(),roles=rows,
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,memory.used,utilization.gpu','--format=csv,noheader'],text=True).strip(),
    concurrent_training_owners=2,training_finish_bjt_range=['2026-12-04T07:48:00+08:00','2026-12-04T07:53:00+08:00'],
    development_finish_bjt_range=['2026-12-04T08:05:00+08:00','2026-12-04T08:20:00+08:00'],
    scope='Current registered 60-pass/9311-update recurrent-local A/B training and subsequent 32 development opportunities; excludes further research and independent final evaluation',
    uncertainty='Measured recent throughput; no guarantee. Resource changes and startup retries extend the estimate.',
    parallel_policy='Two independent A/B owners already overlap on one GPU; publication and CPU audits overlap without launching duplicate trainers.',
    final_test_opened=False,training_complete=False,
    publication_target='https://github.com/mao455/bcrl_visualTactile/tree/feature/tight-state-foundation')
target=evidence/'parallel_training_eta_20261204_0730.json'
assert not target.exists();target.write_text(json.dumps(snapshot,ensure_ascii=False,indent=2)+'\n')
shutil.copy2(__file__,evidence/'reproduction_scripts/publish_parallel_snapshot.py')
report=project/'research_docs/AB_NEXT_STAGE_20261203.md'
text=report.read_text();start=text.index('截至12月4日06:24');end=text.index('截至目前的完整开发矩阵',start)
text=text[:start]+'''截至12月4日07:30，最新建议监督自主开发闭合：A旧8/新8为1/8、0/8，B为2/8、2/8；30合法完整、2动作前碰撞拒绝、0技术未知。相对中心门，A少一例、B多一例，配对区间跨零，未建立可靠晋升。80–90%目标仍未实现。

两路可训练128维GRU局部记忆正在并行训练，同110训练/6验证、仅22422实际执行专家标签、原冻结完整父本、固定60轮/9311更新；恢复原数据以单独检验连续记忆。两路约20/60轮，实测最近每轮26–27秒，预计北京时间12月4日07:48–07:53完成当前训练、08:05–08:20完成后续32自主开发。这是当前批次估计，不含之后的学习、新16开发或独立终测，也不是保证。详细快照见evidence/ab_next_stage_20261203_01/parallel_training_eta_20261204_0730.json。

新16开发291204020–035已预留但尚未派发；最后32family291203200–231仍封存，最终候选尚未冻结，任何开发分数均不是独立终测结果。新基线已取消。

'''+text[end:];report.write_text(text)
files=[dict(path=str(p.relative_to(evidence)),sha256=digest(p),bytes=p.stat().st_size) for p in sorted(evidence.rglob('*')) if p.is_file() and p.name!='manifest.json']
(evidence/'manifest.json').write_text(json.dumps(dict(files=files,total_bytes=sum(r['bytes'] for r in files)),ensure_ascii=False,indent=2)+'\n')
print(json.dumps(dict(snapshot=str(target),files=len(files),roles=[dict(role=r['role'],epoch=r['progress']['epoch'],update=r['progress']['update']) for r in rows]),ensure_ascii=False))
