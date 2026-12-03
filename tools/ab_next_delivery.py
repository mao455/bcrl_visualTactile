"""Export completed December A/B evidence without copying models or raw images."""
import gzip
import json
from pathlib import Path
import shutil

from tools.ab_next_stage import ROOT, PROJECT, read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import export_evaluation


def main():
    dest = PROJECT / 'research_docs/evidence/ab_next_stage_20261203_01'
    dest.mkdir(parents=True, exist_ok=True)
    copied = []

    def copy(path):
        target = dest / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        copied.append(dict(source=str(path), destination=str(target.relative_to(dest)),
                           sha256=sha256(path), bytes=path.stat().st_size))

    for name in ['window.json', 'registration.json', 'scope_change_no_new_baseline.json',
                 'session.json', 'provenance/accepted_models.json',
                 'restored72/complete.json']:
        copy(ROOT / name)
    for path in sorted((ROOT / 'cadence_audit').iterdir()):
        if path.is_file():
            copy(path)
    for batch in sorted(ROOT.glob('cadence_k*_attempt01')):
        assert read(batch / 'project_exit.json')['children_reaped']
        export_evaluation(batch, dest / batch.name)
    for batch in sorted(ROOT.glob('matched_eval_*_attempt01')):
        assert read(batch/'project_exit.json')['children_reaped']
        export_evaluation(batch,dest/batch.name)
    for path in sorted((ROOT/'matched_audit').glob('*')):
        if path.is_file():copy(path)
    for name in ['matched_evaluation_registration.json','h12_registration.json']:
        copy(ROOT/name)
    for identity in ['matched_h24_e08', 'matched_h24_e08_recovery01']:
        source = ROOT / identity
        assert read(source / 'project_exit.json')['children_reaped']
        for path in sorted(source.rglob('*')):
            if path.is_symlink() or not path.is_file():
                continue
            if path.suffix == '.json':
                copy(path)
            elif path.suffix in ('.jsonl', '.log'):
                target = dest / path.relative_to(ROOT)
                target = target.with_suffix(target.suffix + '.gz')
                target.parent.mkdir(parents=True, exist_ok=True)
                with path.open('rb') as src, gzip.open(target, 'wb') as out:
                    shutil.copyfileobj(src, out)
    artifacts = []
    learning = ROOT / 'matched_h24_e08_recovery01'
    for role in ('A', 'B'):
        for name in ['comparison_epoch_8.pt', 'last.pt', 'best.pt']:
            path = learning / role / 'backend' / role / 'training' / name
            artifacts.append(dict(role=role, path=str(path), sha256=sha256(path),
                                  bytes=path.stat().st_size, uploaded=False))
    atomic_json(dest / 'local_model_manifest.json', artifacts)
    atomic_json(dest / 'copy_receipts.json', copied)
    (dest / 'README.md').write_text(
        '# A/B 下一阶段阶段性证据\n\n'
        '48 个旧权重 cadence 开发机会均已合法完成；匹配后端各 8 轮/918 新更新完成。'
        '匹配后端16个合法完整开发机会：A-K6 2/8、B-K3 1/8，成功总数没有增加。'
        'H12代码与109项检查完成，训练和独立终测尚未完成，不能称性能提升。\n\n'
        '`cadence_audit/` 提供逐例成功、阶段、配对与真实时延；六个 cadence 目录包含'
        '逐回合结果、初态、布局、时间及原生指标输入。`matched_h24_e08*` 保留失败尝试、'
        '恢复后的缓存索引、配置、逐更新曲线、终态与进程回收回执。'
        '`local_model_manifest.json` 给出本地权重 SHA；权重、原始 HDF5、RGB-D 和视频留本机。\n\n'
        '复核：`.venv_isaacsim/bin/python -m tools.ab_next_report`；'
        '重新导出：`.venv_isaacsim/bin/python -m tools.ab_next_delivery`。'
        '不要重新派发已消耗的旧策略机会或打开封存终测。\n')
    files = [dict(path=str(p.relative_to(dest)), sha256=sha256(p), bytes=p.stat().st_size)
             for p in sorted(dest.rglob('*')) if p.is_file() and p.name != 'manifest.json']
    atomic_json(dest / 'manifest.json', dict(files=files, total_bytes=sum(x['bytes'] for x in files)))
    print(json.dumps(dict(directory=str(dest), files=len(files), bytes=sum(x['bytes'] for x in files))))


if __name__ == '__main__':
    main()
