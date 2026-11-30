# 本轮命令、资产和复核入口

工作目录为 `/home/CNS2025331827/docs/bc+rl_RSS`；使用 `.venv_isaacsim/bin/python`。本轮 root 为 `outputs/visuotactile/run/vitacformer_readout_20261129_01`。以下命令以已保留资产为前提；公开 Git 包不含原始 RGB/HDF5、模型大权重、ImageNet 缓存或 Isaac Sim 安装。已耗尽的自主机会不可重启，复核先使用保存的逐例输入。训练源码身份见 `training_preregistration.json`，正式终测身份见 `final32/freeze.json`；报告/命令整理发生在训练完成之后，不改变权重。

## 1. 固定作者源与本机资产

作者只读版本：`https://github.com/RoboVerseOrg/ViTacFormer/tree/d94788272b5f5e18a80bf62e3e5d51e7d2581d77`。本机原始快照为 `outputs/diagnostics/vitacformer_migration_20261129_01/upstream_readonly`。`third_party/vitacformer/UPSTREAM.json` 列出原文件 SHA；`upstream_changes.patch` 比较原始源码与本轮正式副本，`source_extractions.json` 说明训练、优化器、调度和聚合的抽取位置。原 Apache/DETR 许可证随代码保留。

在缺少只读快照的新检出环境中，可将上述固定提交的归档解压至该诊断路径；不要在作者仓编辑或推送。原始数据与外部软件必须另行恢复到清单中的路径。`raw_source_protection_audit.json` 对本轮全部 262 个真实源轨迹重新做 SHA 核对。

唯一数据入口：`outputs/visuotactile/run/tight_full_curve_20261127_01/plus_corrected24/B/state_data/data.json`，SHA `ea94f44454601ab772901176e1ba9248ebafe00364de5a15bb197d453a6908aa`。训练 256、验证 6；60,928/1,843 合法锚点。冻结 B/旧 V 路径与 SHA 见主报告和评估注册。

## 2. 实际有限工作进程命令

这些 job/session JSON 是当时真正使用的参数和截止；现在仅供检查，不应重启已完成的 owner。

```bash
.venv_isaacsim/bin/python -m tools.tight_project train --job outputs/visuotactile/run/vitacformer_readout_20261129_01/owners/train_first01/job.json
.venv_isaacsim/bin/python -m tools.tight_project train --job outputs/visuotactile/run/vitacformer_readout_20261129_01/owners/train_first_resume_20261129_201230/job.json
.venv_isaacsim/bin/python -m tools.tight_project train --job outputs/visuotactile/run/vitacformer_readout_20261129_01/owners/train_last01/job.json
.venv_isaacsim/bin/python -m tools.tight_project evaluate --job outputs/visuotactile/run/vitacformer_readout_20261129_01/owners/formal_development01/job.json
.venv_isaacsim/bin/python -m tools.tight_project evaluate --job outputs/visuotactile/run/vitacformer_readout_20261129_01/owners/final32_01/job.json
```

作者训练调用链为 `tools.tight_project → tools.vitacformer.train → vitac_training.train → vitac_model.forward → third_party/vitacformer/imitate_episodes.forward_pass → ACTPolicy.__call__ → DETRVAE.forward → ACTPolicy 的 L1+10KL+触觉L1 → vitac_training.train 中 (loss * 实际microbatch/128).backward() → 作者 configure_optimizers() 返回的 AdamW.step → 作者依赖的余弦 scheduler.step`。每个有效 batch 只执行一次 optimizer/scheduler step。推理链为 `tight_evaluate → tight_fresh_batch_run → ViTacBatchedController → NativeLane → InferencerV3.action_aggregate → 原生投影 → 原生执行器`。

首版读出为 0，末层版为 6；两个头共同使用这个配置。`locked_config.json` 和 checkpoint 都保存该值，加载时与计划核对。两套配置除该字段外完全相同；实际初始参数来自同一个 `initial_state.pt`。

## 3. 在新 root 重建训练（不是继续本轮）

需要另有新运行授权时，选新的输出目录并保持同一数据。以下示例使用 `outputs/visuotactile/run/vitac_readout_reproduction_NEW`；它不会复制项目。先恢复第 1 节的外部资产。

```bash
.venv_isaacsim/bin/python -m tools.vitacformer session --root outputs/visuotactile/run/vitac_readout_reproduction_NEW/data --session-root outputs/visuotactile/run/vitac_readout_reproduction_NEW/owners/prepare01 --phase prepare --hours 24 --config configs/vitacformer_author_first.json
.venv_isaacsim/bin/python -m tools.tight_project prepare --job outputs/visuotactile/run/vitac_readout_reproduction_NEW/owners/prepare01/job.json
```

该准备 job 执行原始读取、训练统计、派生 RGB、三个小验收和真实 batch 的显存/吞吐探针；探针权重丢弃。CPU/在线张量 parity、作者原生维数 parity、逐层梯度、斜坡聚合验收分别落盘。准备仍需第 1 节列出的旧开发块用于聚合复核。

用下列脚本建立同一个 seed0 初始 state_dict，并为两组建立共享数据链接。ImageNet ResNet18 初始化来自 `resnet18-f37072fd.pth`。新文件的序列化 SHA 可与历史不同，必须验证张量值；如需逐字节复现初始文件，直接恢复主报告指定的 `initial_state.pt`。

```bash
.venv_isaacsim/bin/python - <<'PY'
import json, shutil
from pathlib import Path
import torch
from visuotactile.vitac_training import seed_all, sha
from visuotactile.vitac_model import make_policy
from visuotactile.training_resources import atomic_json
r=Path('outputs/visuotactile/run/vitac_readout_reproduction_NEW').resolve()
seed_all(0)
p=make_policy(0)
torch.save(dict(model=p.model.state_dict(),seed=0,readout_independent=True),r/'initial_state.pt')
for role,layer in [('first',0),('last',6)]:
    d=r/role; d.mkdir()
    for name in ['records.pt','normalization.json','rgb180x320','data_contract.json']:
        (d/name).symlink_to(Path('../data')/name)
    cfg=json.loads((r/'data/locked_config.json').read_text())
    cfg.pop('measured_compute_hours',None)
    cfg.update(decoder_readout=layer,initial_state=str(r/'initial_state.pt'),initial_state_sha256=sha(r/'initial_state.pt'))
    atomic_json(d/'locked_config.json',cfg)
    shutil.copy2(r/'data/throughput_profile.json',d/'throughput_profile.json')
PY
```

还需先注册独立评估计划。`configs/vitacformer_readout_evaluation.json` 中本轮 291130000–031 已打开，**不能作为新盲测重复使用**。新配置必须换未出现过的 32 个 family，经现有 registry 的元数据排重；开发仍为 28851006/28851000。对旧 V 的四个聚合开发机会使用 `configs/vitacformer_aggregation_development.json`，而非正式权重。先有限 `aggregation_development` job，取得 `aggregation_development/acceptance.json`，再开始正式训练。

```bash
.venv_isaacsim/bin/python -m tools.vitacformer register --root outputs/visuotactile/run/vitac_readout_reproduction_NEW --plan PATH_TO_NEW_REGISTERED_EVALUATION_CONFIG.json
.venv_isaacsim/bin/python -m tools.vitacformer session --root outputs/visuotactile/run/vitac_readout_reproduction_NEW --session-root outputs/visuotactile/run/vitac_readout_reproduction_NEW/owners/aggregation01 --phase aggregation_development --hours 4 --config configs/vitacformer_author_first.json --evaluation-config configs/vitacformer_aggregation_development.json
.venv_isaacsim/bin/python -m tools.tight_project evaluate --job outputs/visuotactile/run/vitac_readout_reproduction_NEW/owners/aggregation01/job.json
.venv_isaacsim/bin/python -m tools.vitacformer session --root outputs/visuotactile/run/vitac_readout_reproduction_NEW/first --session-root outputs/visuotactile/run/vitac_readout_reproduction_NEW/owners/train_first01 --phase train --hours 24 --config configs/vitacformer_author_first.json
.venv_isaacsim/bin/python -m tools.tight_project train --job outputs/visuotactile/run/vitac_readout_reproduction_NEW/owners/train_first01/job.json
.venv_isaacsim/bin/python -m tools.vitacformer session --root outputs/visuotactile/run/vitac_readout_reproduction_NEW/last --session-root outputs/visuotactile/run/vitac_readout_reproduction_NEW/owners/train_last01 --phase train --hours 24 --config configs/vitacformer_author_last.json
.venv_isaacsim/bin/python -m tools.tight_project train --job outputs/visuotactile/run/vitac_readout_reproduction_NEW/owners/train_last01/job.json
```

技术中断仅在原截止内创建新 owner，`session ... --resume`，不能覆盖失败 owner；训练从 `resume.pt` 恢复 model、AdamW、scheduler、CPU/CUDA/NumPy/Python RNG、epoch/cursor 和 coverage，durable 状态之后的日志尾部单独保留并剔除。原始训练 60 完整遍历结束后，先做固定末轮的 development，再创建 `--phase test` 的有限 evaluate job，`--evaluation-config` 指向同一新注册配置。模型、源代码和 registry 会在首个新初态打开前冻结。

## 4. 原机离线重算与轻量包复核

```bash
.venv_isaacsim/bin/python -m pytest tests/test_vitacformer.py -q
.venv_isaacsim/bin/python -m tools.vitacformer report --root outputs/visuotactile/run/vitacformer_readout_20261129_01 --config configs/vitacformer_author_first.json
```

`report` 只读已存结果并导出 summary/CSV、每锚点曝光、训练曲线和轻量物理证据，不调用模拟器或训练。公开包包含 `metric_inputs.npz`（原生几何/触觉诊断数值）、`trace.npz`（名义/投影命令、实际 q、执行器目标等）、逐例 JSON、所有尝试的压缩日志。完整 HDF5、RGB 和 plans 大载荷留在相同绝对源路径。`export_manifest.json` 可比对原件/导出件的 SHA；顶层清单可脱离原机验证公开文件。用 `metrics_from_inputs` 与 `paired_interval` 可在公开包上重算指标和三组合法配对区间；0/0 bootstrap 退化时同时报告保守精确界，不能当作等效证明。

本轮三策略同波在原生物理初始化阶段连续达到启动上限后，新增了 `physical_batch_amendment.json`：后续每波最多两个 lane，各机会独立累计所有旧/新计划中的启动数，最多三次。正式开发续行 owner 为 `formal_development_recovery02`。第一个开发家族已耗尽三次启动，未追加；第二个开发家族的原 attempt01 在编排修复时提前中断，也计入三策略各自的第一尝试。该技术修正在新32打开前登记并纳入 freeze，未修改权重、控制器、数据或成功标准。它只说明本次运行如何恢复，不能证明三 lane 就是底层挂起原因。
