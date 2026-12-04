"""Publish small numerical evidence, immutable provenance and truthful stage status."""
import argparse, gzip, hashlib, json, time
from pathlib import Path
import h5py
import numpy as np
from tools.ab_next_stage import ROOT, PROJECT, read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import export_evaluation

p = argparse.ArgumentParser()
p.add_argument('phase', choices=['launch', 'training', 'complete'])
args = p.parse_args()
out = PROJECT/'research_docs/evidence/ab_next_stage_20261203_01'
collection = ROOT/'sensor_takeover01_attempt01'
audit = read(collection/'summary.json')
assert audit['complete'] and audit['all_attempts_reaped']
receipts = []

def copy(path):
    if path.is_symlink() or not path.is_file():
        return
    assert path.suffix in ('.json', '.jsonl', '.py', '.log', '.csv', '.npz', '.md')
    payload = path.read_bytes()
    assert len(payload) < 16*2**20
    dest = out/path.relative_to(ROOT)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix in ('.log', '.jsonl'):
        dest = dest.with_suffix(dest.suffix+'.gz')
        dest.write_bytes(gzip.compress(payload, mtime=0))
    else:
        dest.write_bytes(payload)
    receipts.append(dict(source=str(path), snapshot_utc=time.time(),
        source_snapshot_sha256=hashlib.sha256(payload).hexdigest(),
        published=str(dest.relative_to(out)), published_sha256=sha256(dest)))

for attempt in read(collection/'transition.json')['attempts']:
    root = Path(attempt['root'])
    assert read(root/'project_exit.json')['children_reaped']
    export_evaluation(root, out/root.relative_to(ROOT))
for row in audit['rows']:
    if not (row['legal'] and row['software_complete']):
        continue
    root = Path(row['path'])
    with h5py.File(root/'numeric.h5') as f:
        tr = f['episode/transition']
        values = {k:tr[k][:] for k in ['step_id','target_before_rad',
            'target_after_rad','submitted_action','expert_shadow_command',
            'expert_actor_input_diagnostic','expert_raw_policy_mean_before_clip']}
        values.update({k:tr['dagger/'+k][:] for k in
            ['control_source','expert_label_valid','u_expert','q_reached']})
        values['proprio'] = f['episode/obs/proprio'][:]
        values['native_complete'] = tr['native_success_diagnostic/complete'][:]
        values['joint_position_after'] = tr['diagnostics_after/joint_position_rad'][:]
    mask = values['expert_label_valid'].astype(bool)
    assert not mask[values['control_source']==0].any()
    assert np.array_equal(values['u_expert'][mask],values['target_after_rad'][mask])
    dest = out/root.relative_to(ROOT)/'actual_takeover_execution.npz'
    np.savez_compressed(dest, **values)
    receipts.append(dict(source=str(root/'numeric.h5'), source_sha256=sha256(root/'numeric.h5'),
        extraction='Exact numerical arrays; no images, raw HDF5 or model payload',
        published=str(dest.relative_to(out)), published_sha256=sha256(dest)))
for path in collection.glob('*.json'):
    copy(path)
folders = [collection/'learning_data_attempt01', ROOT/'sensor_geometry_sensor_takeover01_v1',
    ROOT/'sensor_takeover01_geometry_staged_v1', ROOT/'staging/sensor_takeover01',
    ROOT/'staging/sensor_takeover01_learning']
folders += [ROOT/f'sensor_takeover01_local_{role}_e60_attempt01' for role in 'AB']
for folder in folders:
    for path in sorted(folder.rglob('*')):
        if path.suffix in ('.json', '.jsonl', '.py', '.log', '.csv'):
            copy(path)
for path in sorted(ROOT.glob('sensor_takeover01*.json')):
    copy(path)
for path in sorted((ROOT/'staging').glob('sensor_takeover01*.log')):
    copy(path)

if args.phase=='complete':
    for path in sorted(ROOT.glob('development_matrix_v6.*')):copy(path)

reg = read(ROOT/'sensor_takeover01_local_A_e60_attempt01/registration.json')
suffix = {'launch':'启动', 'training':'完成，32自主开发进行中', 'complete':'与32自主开发闭合'}[args.phase]
summary = '## 2026-12-04 实际传感教师纠偏16机会闭合，125池学习' + suffix + '\n\n'
assert 118+audit['admitted_corrections']==125
summary += '；'.join(f"{r['role']}8机会、{r['switched']}次触发、{r['expert_rescue']}次教师救回、未接管自主成功{r['unassisted_success']}" for r in audit['summaries'])
summary += f"。16合法完整、0非法、0技术未知，全部采集owner回收，认证并集{audit['owner_union_s']/60:.3f}分钟。7条实际成功后缀共{audit['admitted_ticks']}标签准入；教师救回不是A/B自主成功，未触发失败全部保留。\n\n"
summary += f"原118记录/24983标签、6验证及所有旧mask逐张量保持，新125训练共{reg['expected_legal_population']}实际执行标签、{reg['expected_gradient_eligible_population']}中心门正值。原30动作/本体与几何affine保持；124旧几何缓存逐SHA复用，新增7历史由已并行完成的16条CPU传感重放中按准入身份复用。原始源不写入，学生前缀/两拍交接仍mask0，无建议overlay。\n\n"
if args.phase == 'launch':
    summary += f"两路同原冻结完整父本与共同初始化，中心MLP197→256→256→29固定60完整轮，预登记{reg['predicted_updates']}更新。数据与更新数同时变化，不称等更新对照。真实新源CUDA加载/临时更新门禁先于正式学习；本条只记录启动，不宣称学习闭合或自主收益。预计完整双路学习15–25分钟、32自主开发另15–25分钟，缓存准备及共享等待另计，按实测修订。\n\n"
else:
    training = read(ROOT/'sensor_takeover01_local_training_complete.json')
    assert training['complete']
    for row in training['rows']:
        summary += f"{row['role']}60完整轮/{row['actual_adapter_updates']}实际更新，正梯度{row['positive_gradient_optimizer_updates']}、零梯度{row['zero_gradient_optimizer_updates']}，末轮SHA {row['backend_sha256']}；原前端/原后端所有张量冻结。"
    summary += f"全部26165实际标签及18242门正值标签各60不同更新。两学习owner并集{training['owner_union_s']/60:.3f}分钟，含缓存/门禁/验证/等待，非GPU小时，均已回收。\n\n"
if args.phase == 'training':
    summary += '13:13双路学习真实完成，32完整自主开发已接续，预计另15–25分钟，非保证；尚未闭合前不报告本轮自主成功率。\n\n'
if args.phase == 'complete':
    development = read(ROOT/'sensor_takeover01_local_audit_v1/summary.json')
    assert development['complete']
    for role in 'AB':
        for root in sorted(ROOT.glob(f'sensor_takeover01_local_eval_{role}_e60_attempt*')):
            assert read(root/'project_exit.json')['children_reaped']
            export_evaluation(root, out/root.relative_to(ROOT))
    for path in (ROOT/'sensor_takeover01_local_audit_v1').glob('*'):
        copy(path)
    summary += f"开发owner并集{development['owner_union_s']/60:.3f}分钟，全部回收。\n\n"
    for row in development['cohorts']:
        summary += f"{row['role']} {row['cohort']}严格{row['confirmed_success']}/8、合法{row['legal_complete']}、非法{row['illegal']}、未知{row['technical_unknown']}；"
    summary += '两组均已反复打开开发，不能称独立终测。\n\n'
    for row in development['timing']:
        if row['phase']=='all':
            t=row['observation_to_next_observation_s']
            summary+=f"{row['role']}完整暖态循环p50/p95 {t['p50']*1000:.2f}/{t['p95']*1000:.2f}ms；"
    summary+='\n\n'
    for row in development['summaries']:
        pair=row['paired']
        summary+=f"{row['role']}主要阶段计数{row['stages']}；失败分布{row['failures']}。"
    summary+='两组与上一118池完整对照的合法配对统计保留在权威审计中；小开发集尚不支持可靠晋升。\n\n'
    summary+='全131历史CPU条件拟合：新1082个门正值实际后缀上手MSE A2.3033e-4→1.7887e-4、B2.8512e-4→2.1191e-4rad²，六验证改善很小；离线误差不能代替自主收益。冻结局部输入缓存仅暂存，CPU分组算术不同，B六次临时更新参数最大差1.3225e-5；未安装或宣称整轮加速。\n\n'
summary += 'A H24/K6、B真正H12/K3、DDIM16与原执行器保持；仿真前端10/20Hz、反馈/动作60Hz、物理120Hz，墙钟实时性另测。最终291203200–231仍封存，80–90%未实现，新基线取消。源码、轻量数值与实际训练回执发布大仓，原始RGB-D/HDF5/视频/权重/缓存留本机。\n\n'
for path in [PROJECT/'AGENTS.md',PROJECT/'research_docs/SESSION_HANDOFF.md',
             PROJECT/'research_docs/CHANGELOG.md',out/'README.md']:
    text=path.read_text()
    if summary.splitlines()[0] not in text:
        path.write_text(summary+text)
path=PROJECT/'research_docs/AB_NEXT_STAGE_20261203.md'
if summary.splitlines()[0] not in path.read_text():
    path.write_text((path.read_text().rstrip()+'\n\n'+summary).rstrip()+'\n')
atomic_json(out/f'sensor_takeover01_{args.phase}_copy_receipts.json',receipts)
files=[dict(path=str(path.relative_to(out)),sha256=sha256(path),bytes=path.stat().st_size)
       for path in sorted(out.rglob('*')) if path.is_file() and path!=out/'manifest.json']
assert max(row['bytes'] for row in files)<16*2**20
atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(row['bytes'] for row in files)))
print(json.dumps(dict(phase=args.phase,files=len(files),copied=len(receipts))))
