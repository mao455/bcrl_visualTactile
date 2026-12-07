"""Compact, evidence-based status/report for the registered formal experiment.

No model inference, simulator startup, raw-data reads, or training mutation.
"""
import argparse
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time

ROOT = Path(__file__).resolve().parents[1]
STAGES = (("visual_history_b", "frontend", 60, 63),
          ("visual_history_b", "backend", 60, 125),
          ("implicitrdp_fp", "frontend", 600, 409))


def read_json(file, default=None):
    try:
        return json.loads(Path(file).read_text())
    except FileNotFoundError:
        return default


def read_lines(file):
    try:
        lines = Path(file).read_text().splitlines(keepends=True)
    except FileNotFoundError:
        return []
    rows = []
    for i, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            # A writer may currently be appending the final JSONL record.
            if i != len(lines) - 1 or line.endswith('\n'):
                raise
    return rows


def curve_summary(rows, required):
    # A crash can replay updates after the last durable checkpoint. Retain the
    # latest completed attempt for each update, never sum duplicate ages.
    by_update = {int(r['updates']): r for r in rows}
    ordered = [by_update[k] for k in sorted(by_update)]
    warm = [r for r in ordered if r.get('epoch', 0) >= 1][-200:]
    recent = warm if warm else ordered[-200:]
    seconds = [r['step_seconds'] + r.get('pacing_seconds', 0.) for r in recent
               if r.get('step_seconds', 0.) > 0.]
    update = max(by_update, default=0)
    speed = statistics.mean(seconds) if seconds else None
    return dict(updates=update, required_updates=required,
                logged_unique_updates=len(by_update), replayed_log_rows=len(rows)-len(by_update),
                warm_measurement=bool(warm), measured_steps=len(seconds),
                recent_seconds_per_update=speed,
                remaining_compute_seconds=None if speed is None else max(required-update, 0)*speed,
                eta_scope='recent training work+pacing; excludes evaluation, cache building, checkpoint IO, failures and shared-resource changes',
                last_loss=ordered[-1].get('loss') if ordered else None,
                peak_cuda_bytes=max((r.get('peak_cuda_bytes',0) for r in ordered),default=0))


def evaluation_summary(result):
    episodes = result.get('episodes', [])
    specs = result.get('registration', {}).get('specifications', [])
    ids = [r.get('identity') for r in episodes]
    expected = [r.get('identity') for r in specs]
    legal = [r for r in episodes if r.get('legal')]
    terminal = all(r.get('software_complete') and
                   (r.get('terminal', {}).get('terminated') or r.get('terminal', {}).get('truncated'))
                   for r in legal)
    complete = bool(result.get('software_complete') and result.get('complete_native_episodes') and
                    len(ids) == len(expected) == 12 and len(set(ids)) == 12 and
                    set(ids) == set(expected) and terminal and
                    all(r.get('software_complete') for r in episodes))
    errors = {}
    for key in ('maximum_command_to_pd_error_rad', 'maximum_pd_substep_target_error_rad'):
        values=[r.get(key) for r in legal]
        errors[key]=max(values) if values and all(isinstance(v,(int,float)) and math.isfinite(v) and v>=0 for v in values) else None
    execution_verified=bool(legal) and all(v is not None and v<=1e-6 for v in errors.values())
    latency = {}
    for kind in ('complete_cycle', 'policy', 'environment_step'):
        values = [r['latency'][kind] for r in legal if kind in r.get('latency', {})]
        if values:
            latency[kind] = dict(episode_mean_ms_range=[min(v['mean_ms'] for v in values),max(v['mean_ms'] for v in values)],
                                episode_p95_ms_range=[min(v['p95_ms'] for v in values),max(v['p95_ms'] for v in values)])
    return dict(complete=complete, registered=len(specs), recorded=len(episodes),
                frontend_only=result.get('frontend_only'), summary=result.get('summary',{}),
                latency=latency, execution_errors=errors, execution_verified=execution_verified,
                first_observed_deviations={r['identity']:r.get('first_observed_deviation') for r in legal},
                deviation_scope='past-only diagnostic screen; null does not establish absence of deviation',
                frontend_sha256=result.get('registration',{}).get('frontend_sha256'),
                backend_sha256=result.get('registration',{}).get('backend_sha256'))


@functools.lru_cache(maxsize=32)
def _milestone_metadata(filename, inode, size, mtime_ns):
    file=Path(filename)
    import torch
    value = torch.load(file, map_location='cpu', weights_only=False, mmap=True)
    digest=hashlib.sha256()
    with file.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
    return dict(epoch=value['epoch'],updates=value['updates'],identity=value['identity'],sha256=digest.hexdigest())


def milestone_metadata(file):
    if not file.exists():return None
    st=file.stat()
    return _milestone_metadata(str(file),st.st_ino,st.st_size,st.st_mtime_ns)


def resource_summary(rows):
    samples=[r['utilization_percent'] for r in rows if 'utilization_percent' in r]
    weighted=seconds=0.;groups={}
    for current,following in zip(rows,rows[1:]):
        duration=following.get('utc',0)-current.get('utc',0)
        if not 0<duration<=60 or 'utilization_percent' not in current:continue
        value=current['utilization_percent'];weighted+=duration*value;seconds+=duration
        item=groups.setdefault(current.get('task','unknown'),dict(sampled_seconds=0.,weighted_gpu_percent=0.))
        item['sampled_seconds']+=duration;item['weighted_gpu_percent']+=duration*value
    for item in groups.values():item['weighted_gpu_percent']/=item['sampled_seconds']
    return dict(samples=len(samples),sample_mean_gpu_percent=statistics.mean(samples) if samples else None,
                sampled_seconds=seconds,time_weighted_gpu_percent=weighted/seconds if seconds else None,by_task=groups,
                maximum_memory_mib=max((r.get('memory_mib',0) for r in rows),default=0),
                scope='whole-device periodic samples; intervals over60s excluded; includes other users and is not exclusive GPU time')


def build_report(root=ROOT, output=None):
    root=Path(root); output=Path(output or root/'outputs/formal_20261206')
    owner=read_json(output/'status.json', {})
    stages={}; evaluations={}; validations={}
    for method, stage, epochs, steps in STAGES:
        directory=root/'outputs'/method
        prefix='backend_' if stage=='backend' else ''
        stats=curve_summary(read_lines(directory/(prefix+'curve.jsonl')),epochs*steps)
        stats.update(epochs_completed=stats['updates']//steps, required_epochs=epochs)
        key=method+'/'+stage
        evaluations[key]={};validations[key]={}
        for file in sorted((directory/'validation').glob(stage+'_epoch_*.json')):
            validations[key][file.stem]=read_json(file)
        for file in sorted((directory/'evaluations').glob(stage+'_epoch_*/result.json')):
            evaluations[key][file.parent.name]=evaluation_summary(read_json(file))
        config=read_json(root/'configs'/(method+'.json'),{})
        milestones=config.get('backend_milestones' if stage=='backend' else 'milestones',[])
        verified={}
        for e in milestones:
            name=f'{stage}_epoch_{e:04d}'
            value=evaluations[key].get(name,{})
            metadata=milestone_metadata(directory/(name+'.pt'))
            digest_key='backend_sha256' if stage=='backend' else 'frontend_sha256'
            checkpoint_ok=bool(metadata and metadata['epoch']==e and metadata['updates']==e*steps and
                               metadata['identity'].get('config')==config and metadata['identity'].get('stage')==stage)
            result_ok=bool(value.get('complete') and value.get('execution_verified') and metadata and value.get(digest_key)==metadata['sha256'] and
                           (method!='visual_history_b' or value.get('frontend_only')==(stage=='frontend')))
            if stage=='backend' and metadata:
                result_ok=result_ok and value.get('frontend_sha256')==metadata['identity'].get('frontend_sha256')
            receipt=validations[key].get(name,{})
            metrics=receipt.get('metrics',{})
            covered=metrics.get('valid_ticks',0) if stage=='backend' else metrics.get('execution_channels',0)//29
            validation_ok=bool(metadata and receipt.get('checkpoint_sha256')==metadata['sha256'] and
                               receipt.get('identity',{}).get('config')==config and receipt.get('identity',{}).get('stage')==stage and
                               covered==1843 and all(math.isfinite(v) for v in metrics.values() if isinstance(v,(float,int))))
            if stage=='backend' and metadata:validation_ok=validation_ok and receipt.get('frontend_sha256')==metadata['identity'].get('frontend_sha256')
            if receipt:receipt['verified']=validation_ok
            verified[e]=dict(checkpoint=checkpoint_ok,evaluation=result_ok,validation=validation_ok)
            if value:value['checkpoint_binding_verified']=checkpoint_ok and result_ok
        final=verified.get(epochs,{})
        stats['final_checkpoint_verified']=final.get('checkpoint',False)
        stats['final_evaluation_complete']=final.get('evaluation',False)
        stats['all_milestone_evaluations_complete']=bool(milestones) and all(v['checkpoint'] and v['evaluation'] for v in verified.values())
        stats['all_milestone_validations_complete']=bool(milestones) and all(v['validation'] for v in verified.values())
        stats['state']='complete' if all((stats['final_checkpoint_verified'],stats['final_evaluation_complete'],stats['all_milestone_evaluations_complete'],stats['all_milestone_validations_complete'])) else ('in_progress' if stats['updates'] else 'not_started')
        stages[key]=stats
    resources=read_lines(output/'resources.jsonl')
    return dict(generated_utc=time.time(),state='complete' if all(s['state']=='complete' for s in stages.values()) else 'incomplete',
                owner=owner,stages=stages,evaluations=evaluations,validations=validations,
                completed_processes=read_json(output/'stages.json',[]),
                weight_audit=dict(theoretical_and_first_shuffle=read_json(output/'weight_audit.json',{}),
                    actual_b=read_json(root/'outputs/visual_history_b/source_weights.json'),
                    actual_fp=read_json(root/'outputs/implicitrdp_fp/source_weights.json'),
                    nominal_frontend_identity=read_json(root/'outputs/visual_history_b/nominal_frontend_identity.json')),
                resources=resource_summary(resources),performance_gates=read_json(output/'performance_gates.json',{}),
                scope='fixed opened train/development states; no sealed final test; no additional data collection')


def render(report):
    lines=[f"正式双线训练状态：{report['state']}。", '',
           f"当前调度状态：{report['owner'].get('state','unknown')}；任务：{report['owner'].get('task','unknown')}。", '',
           '| 阶段 | 状态 | 完成轮数 | 实际更新 | 最近秒/更新 | 剩余计算小时 |',
           '|---|---|---:|---:|---:|---:|']
    for key,s in report['stages'].items():
        speed=s['recent_seconds_per_update'];remaining=s['remaining_compute_seconds']
        lines.append(f"| {key} | {s['state']} | {s['epochs_completed']}/{s['required_epochs']} | {s['updates']}/{s['required_updates']} | {speed:.3f} | {remaining/3600:.2f} |" if speed is not None else f"| {key} | {s['state']} | 0/{s['required_epochs']} | 0/{s['required_updates']} | 未测 | 未测 |")
    lines+=['','时间估计仅外推最近训练步骤，包含已记录的资源节流，排除评估、建缓存、存盘和异常恢复。首轮冷缓存与后续暖缓存须分开解释。','',
            '| 阶段/检查点 | 群组 | 合法/尝试 | 稳定抓持 | 持稳→60mm | 15mm | 首子目标 | 严格成功 |',
            '|---|---|---:|---:|---:|---:|---:|---:|']
    for key,evs in report['evaluations'].items():
        for name,e in evs.items():
            for cohort in ('train','development'):
                s=e['summary'].get(cohort,{})
                if not s:continue
                c=s['counts']; conditional=s.get('held_to_near60')
                lines.append(f"| {key}/{name} | {cohort} | {s['legal']}/{s['attempts']} | {c['held12']} | {conditional if conditional is not None else '无持稳分母'} | {c['first_native15mm_gate']} | {c['native_cumulative10_first_subgoal']} | {c['strict_success']} |")
    lines+=['','固定6条验证历史（1843个有效动作）的回放误差：','',
            '| 阶段/检查点 | 全H MSE rad² | 执行 MSE rad² | 身份与覆盖核验 |',
            '|---|---:|---:|---|']
    for key,values in report.get('validations',{}).items():
        for name,receipt in values.items():
            m=receipt['metrics']
            lines.append(f"| {key}/{name} | {m.get('full_h_mse_rad2','不适用')} | {m.get('execution_mse_rad2',m.get('executed_mse_rad2'))} | {receipt.get('verified',False)} |")
    gates=report.get('performance_gates',{})
    lines+=['','真实短测的完整更新用时与显存（不同冷/暖缓存和批形状，不能据此声称单因素提速）：','',
            '| 性能样本 | 完整更新秒 | CPU输入等待秒 | 峰值分配GiB |',
            '|---|---:|---:|---:|']
    for name,value in gates.get('profiles',{}).items():
        if name.endswith('/profile.json'):
            lines.append(f"| {name} | {value['step_seconds']:.4f} | {value.get('input_wait_seconds','未单列')} | {value['peak_cuda_bytes']/2**30:.2f} |")
    lines+=['',f"确定性B恢复检查：{json.dumps(gates.get('deterministic_b_resume',{}),ensure_ascii=False)}。性能测试临时文件清理状态：{gates.get('cleanup_state','未记录')}，{gates.get('total_bytes',0)}字节。"]
    w=report['weight_audit']
    lines+=['','B目标为全训练池有效源动作等权；重叠窗口逆次数校正，臂手各1/2；尾批不重归一。FP保持有效batch内有效通道masked v-MSE，不引入B的逆重叠校正。',
            '',f"权重实际审计：{json.dumps(w,ensure_ascii=False)}",'',
            f"资源采样：{json.dumps(report['resources'],ensure_ascii=False)}",'',
            '原生终止原因、阶段失败、首次偏离筛查、各回合延迟范围和命令/PD误差保留于同目录summary.json。延迟范围不是池化分位数；首次偏离为历史诊断筛查，null不表示已证明无偏离。', '',
            '只有正式末轮checkpoint年龄、各固定里程碑的完整12初态评估和1843动作离线验证都通过，阶段才标记complete。当前报告不把短训、部分回合或低阶段进度写作正式完成。']
    return '\n'.join(lines)+'\n'


def write_report(root,output):
    report=build_report(root,output)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    for name,text in [('summary.json',json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)),('report.md',render(report))]:
        tmp=output/(name+f'.{os.getpid()}.tmp');tmp.write_text(text);tmp.replace(output/name)
    return report


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',default='outputs/formal_20261206');p.add_argument('--watch',action='store_true')
    a=p.parse_args();out=ROOT/a.output
    if a.watch and (ROOT/'configs/research_cancellation.json').exists():raise SystemExit('Retired report watcher; FP cancelled')
    if not out.resolve().is_relative_to(ROOT/'outputs'):p.error('Report must remain under outputs/')
    while True:
        report=write_report(ROOT,out)
        if not a.watch or report['state']=='complete':break
        owner=report['owner']
        pid=owner.get('owner_pid')
        if pid:
            try:os.kill(pid,0)
            except ProcessLookupError:break
        time.sleep(30)
    print(json.dumps(dict(state=report['state'],owner_state=report['owner'].get('state'),report=str(out/'report.md'))))

if __name__=='__main__':main()
