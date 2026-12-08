"""Small, read-only numerical report for the matched A/B experiment."""
import argparse
import fcntl
import json
import statistics
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = Path('outputs/matched_ab_20261207')
FIELDS = ('held12', 'held_near_hole60', 'first_native15mm_gate',
          'native_cumulative10_first_subgoal', 'strict_success')


def read(file, fallback=None):
    return json.loads(file.read_text()) if file.exists() else fallback


def cohort_summary(rows, cohort):
    rows = [r for r in rows if r['cohort'] == cohort]
    legal = [r for r in rows if r.get('legal') is True and r.get('software_complete')]
    counts = {k: sum(bool(r.get(k)) for r in legal) for k in FIELDS}
    return dict(attempts=len(rows), legal=len(legal),
        illegal=sum(r.get('legal') is False for r in rows),
        technical_unknown=sum(bool(r.get('technical_unknown')) for r in rows),
        counts=counts, held_to_near60=counts['held_near_hole60']/counts['held12'] if counts['held12'] else None,
        failure_stages=dict(Counter(r.get('failure_stage', 'unknown') for r in rows)),
        first_deviations={r['identity']:r['first_observed_deviation'] for r in legal if r.get('first_observed_deviation')},
        latency={r['identity']:r['latency'] for r in legal if r.get('latency')})


def training(root, directory, stage):
    suffix = 'backend_' if stage == 'backend' else ''
    progress = read(root/directory/(suffix+'progress.json'), {})
    curve = root/directory/(suffix+'curve.jsonl')
    samples = []
    if curve.exists():
        for line in curve.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # A writer may currently be appending the final row.
            if row.get('step_seconds', 0) > 0: samples.append(row['step_seconds'])
    mean = statistics.mean(samples[-125:]) if samples else None
    remaining = progress.get('remaining_updates')
    return dict(state=('not_started' if not progress else 'updates_complete' if remaining == 0 else 'incomplete'),
        updates=progress.get('updates', 0), total_updates=progress.get('total_updates'),
        completed_fraction=progress.get('updates', 0)/progress['total_updates'] if progress.get('total_updates') else None,
        rolling_seconds_per_update=mean,
        estimated_compute_seconds=mean*remaining if mean is not None and remaining is not None else None,
        peak_cuda_bytes=progress.get('peak_cuda_bytes'), last_loss=progress.get('loss'),
        note='optimizer receipts; estimate excludes future evaluation, cache generation and external waiting')


def paired_change(before, after):
    if before.get('registration',{}).get('controller_runtime','proposal_history_v1')!=after.get('registration',{}).get('controller_runtime','proposal_history_v1'):
        raise ValueError('Cannot pair different controller runtimes in a learning curve')
    first = {r['identity']:r for r in before['episodes'] if r['cohort'] == 'development'}
    last = {r['identity']:r for r in after['episodes'] if r['cohort'] == 'development'}
    if first.keys() != last.keys(): raise ValueError('Different development cohorts cannot be paired')
    pairs = [k for k in first if first[k].get('legal') is True and last[k].get('legal') is True
             and first[k].get('software_complete') and last[k].get('software_complete')]
    lost = [k for k in pairs if first[k]['strict_success'] and not last[k]['strict_success']]
    gained = [k for k in pairs if not first[k]['strict_success'] and last[k]['strict_success']]
    return dict(legal_pairs=len(pairs), lost=lost, gained=gained,
        lost_details={k:dict(failure_stage=last[k]['failure_stage'],
                            first_deviation=last[k].get('first_observed_deviation')) for k in lost})


def collect(root=ROOT):
    owner = read(root/DIRECTORY/'status.json', {})
    result = dict(utc=time.time(), owner=owner, training={}, evaluations={},
        fp=read(root/DIRECTORY/'fp_retirement.json', {}),
        selection=read(root/DIRECTORY/'selection.json'),
        final=read(root/DIRECTORY/'final_result.json'),
        repair=read(root/DIRECTORY/'issued_history_repair_plan.json'),
        repaired_selection=read(root/DIRECTORY/'issued_history_repaired_selection.json'),
        sealed_test_opened=False)
    for method in ('visual_history_a', 'visual_history_b'):
        for extra in ('', '_dagger01'):
            name = method+extra; directory = Path('outputs')/name
            result['training'][name] = {s:training(root, directory, s) for s in ('frontend', 'backend')}
            # Historical 8-state results are labelled separately from the expanded comparison.
            for kind in ('expanded', 'evaluations', 'expanded_issued_v2'):
                for file in sorted((root/directory/kind).glob('*/result.json')):
                    value = read(file)
                    if not value.get('software_complete') or not value.get('complete_native_episodes'): continue
                    key = '/'.join((name, kind, file.parent.name))
                    result['evaluations'][key] = dict(
                        path=str(file.relative_to(root)), frontend_only=value.get('frontend_only'),
                        controller_runtime=value.get('registration',{}).get('controller_runtime','proposal_history_v1'),
                        command_diagnostics={r['identity']:r.get('controller_commands') for r in value['episodes'] if r.get('controller_commands')},
                        cohorts={c:cohort_summary(value['episodes'], c) for c in ('train', 'development')},
                        offline=read(file.parent/'offline.json'))
    result['b30_vs_b60'] = {}
    for kind in ('evaluations', 'expanded', 'expanded_issued_v2'):
        directory = root/'outputs/visual_history_b'/kind
        before = read(directory/'backend_epoch_0030/result.json')
        after = read(directory/'backend_epoch_0060/result.json')
        if before and after:
            result['b30_vs_b60'][kind] = paired_change(before, after)
    validation = root/'outputs/visual_history_b/validation'
    result['b30_vs_b60']['original_offline'] = {str(e):read(validation/f'backend_epoch_{e:04d}.json', {}).get('metrics') for e in (30, 60)}
    result['complete'] = owner.get('state') == 'complete' and bool(result['final'])
    return result


def number(value, digits=2):
    return '未测' if value is None else f'{value:.{digits}f}'


def render(value):
    owner = value['owner']; state = owner.get('state', 'not_started')
    labels = dict(waiting_external_cross_hand='等待跨手测评释放资源', running='运行中',
                  engineering_failure='工程异常，尚未完成', complete='调度已结束')
    lines = ['# 匹配 A/B 研究实际进度', '',
        '状态：'+labels.get(state, state)+'。本报告只依据落盘数值；阶段测试不等于研究完成。', '',
        'FP 已取消；A/B 共用架构，仅前端监督语义、对应损失和必要归一化不同。封存最终测试集未打开。', '',
        '| 模型 | 阶段 | 实际更新 / 预算 | 最近平均秒/更新 | 剩余训练计算小时 | 峰值显存 GiB |',
        '|---|---|---:|---:|---:|---:|']
    if value.get('repair'):
        lines[4:4]=['已修复控制历史写回。`expanded` / `evaluations` 为旧控制器历史结果；`expanded_issued_v2` 才使用实际提交回执。旧结果不能与修复结果混作同一学习曲线。原 DAgger 采集及补训父本绑定保留，修复后重新选择的最佳模型单独报告。', '']
    for name, stages in value['training'].items():
        for stage, row in stages.items():
            eta = row['estimated_compute_seconds']; memory = row['peak_cuda_bytes']
            lines.append(f"| {name} | {stage} | {row['updates']} / {row['total_updates'] or '未启动'} | {number(row['rolling_seconds_per_update'])} | {number(eta/3600 if eta is not None else None)} | {number(memory/2**30 if memory is not None else None)} |")
    lines += ['', '时间估计仅包括已有实测速率对应的训练更新，不含未来评估、缓存生成和外部等待；不能据此承诺整个研究的完成时间。', '',
        '| 评估 / 初态组 | 合法 / 非法 / 技术未知 | 抓持 | 60mm | 持稳→60mm | 15mm | 首子目标 | 严格成功 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, evaluation in value['evaluations'].items():
        for cohort, row in evaluation['cohorts'].items():
            count = row['counts']; denominator = row['legal']
            cells = [f'{count[k]}/{denominator}' for k in FIELDS]
            lines.append(f"| {name} / {cohort} | {denominator} / {row['illegal']} / {row['technical_unknown']} | {cells[0]} | {cells[1]} | {number(row['held_to_near60']*100 if row['held_to_near60'] is not None else None)}% | {cells[2]} | {cells[3]} | {cells[4]} |")
    if not value['evaluations']: lines += ['', '尚无可核验的完整自主评估结果。']
    lines += ['', '`evaluations` 为原有 8 个开发初态；`expanded` 为本轮 32 个配对开发初态。两者分母不可混用。表中阶段率以合法回合为分母，非法和技术未知另列；训练初态不参与最佳模型选择。', '']
    for kind, change in value.get('b30_vs_b60', {}).items():
        if kind == 'original_offline': continue
        lines += [f"B 第30→60轮（{kind}）：{change['legal_pairs']} 个合法配对，新增成功 {len(change['gained'])}，丢失成功 {len(change['lost'])}。"]
        for identity, detail in change['lost_details'].items():
            event = detail.get('first_deviation') or {}
            lines += [f"- {identity}：{detail['failure_stage']}；首次偏离筛查拍 {event.get('first_regression_transition_tick', '未触发')}，{event.get('reason', '无筛查记录')}。"]
    offline = value.get('b30_vs_b60', {}).get('original_offline', {})
    if offline.get('30') and offline.get('60'):
        x = offline['30']['executed_mse_rad2']; y = offline['60']['executed_mse_rad2']
        lines += ['', f'B 原验证集执行目标 MSE：{x:.7g} → {y:.7g} rad²（下降 {(1-y/x)*100:.2f}%）。离线误差变化不替代闭环结果；偏离筛查描述观察到的阶段，不证明退化的因果机制。', '']
    selected = (value.get('selection') or {}).get('methods', {})
    for name, row in selected.items():
        lines.append(f"{name} 原采集选择的后端轮次：{row['epoch']}；第60轮固定末轮仍保留。")
    for name,row in (value.get('repaired_selection') or {}).get('methods',{}).items():
        lines.append(f"{name} 修复后最佳后端轮次：{row['selected_backend_epoch']}。")
    final = value.get('final')
    if final:
        lines += ['', '| 配对比较 | 合法对数 | 新增成功 | 丢失成功 | 成功净变化 |', '|---|---:|---:|---:|---:|']
        for name, row in final['comparisons'].items():
            lines.append(f"| {name} | {row['legal_pairs']} | {len(row['gained'])} | {len(row['lost'])} | {row['net']} |")
            if row['lost']: lines.append('\n丢失成功初态（'+name+'）：'+', '.join(row['lost'])+'。\n')
    else: lines += ['', '共享 DAgger 和四组最终配对结果尚未闭合，不作方法优劣或 DAgger 收益结论。']
    if owner.get('error'): lines += ['', '最近工程异常：`'+str(owner['error']).replace('`', "'")[-1000:]+'`。']
    return '\n'.join(lines)+'\n'


def write_report(root=ROOT):
    result = collect(root); destination = root/DIRECTORY; destination.mkdir(parents=True, exist_ok=True)
    for filename, text in [('summary.json', json.dumps(result, ensure_ascii=False, indent=2)), ('report.md', render(result))]:
        temporary = destination/(filename+'.tmp'); temporary.write_text(text); temporary.replace(destination/filename)
    return result


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--watch', action='store_true'); args = parser.parse_args()
    directory = ROOT/DIRECTORY; directory.mkdir(parents=True, exist_ok=True)
    with (directory/'report.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            value = write_report()
            if not args.watch or value['owner'].get('state') in ('complete', 'engineering_failure'): break
            time.sleep(30)
    print(str(directory/'report.md'))


if __name__ == '__main__': main()
