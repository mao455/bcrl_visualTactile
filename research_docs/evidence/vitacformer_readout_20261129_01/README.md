> 2026-12-01：旧V重量参数/恢复副本及派生训练缓存已实删；科学结果与本轻量包保留。SHA不是备份，旧模型不能再从该SHA直接重载。参见[新清理清单](../vitacformer_execution_20261130_01/cleanup_complete.json)。

# ViTacFormer 两头读出对照：轻量证据

主报告：[中文结果](../../VITACFORMER_READOUT_20261129.md)。实际root：`/home/CNS2025331827/docs/bc+rl_RSS/outputs/visuotactile/run/vitacformer_readout_20261129_01`。源码与权重身份、所有成功/失败/未知均保留。

- `training_audit.json`、`first/`、`last/`：两组28560真实更新、60轮、完整coverage、阶段/LR、恢复尾部和曲线。
- `data/`、`physical_command_acceptance.json`：原始时钟/实际在线输入、作者原生维数、逐层梯度、聚合斜坡和实际执行器核验。
- `final32/`：冻结身份、逐例CSV、summary和每一次尝试；`development/`与`aggregation_development/`单列，不混入新32。
- 每例`trace.npz`与`metric_inputs.npz`提供数值复核，JSON保留实际布局/碰撞/先验/命令及结局；B的少量`.pt`仅随机状态，不是模型。旧V聚合开发的`plans.npz`是数值预测块。
- `source_extractions.json`、`upstream_changes.patch`与`source_lifecycle_audit.json`：原作者差异、实际反传链、训练核心身份和训练后编排修复。
- `physical_batch_amendment.json`：新32前登记的两lane技术恢复及严格每机会3次计数；底层play挂起原因未查明。
- `evaluation_audit.json`、`closure_audit.json`、`publication_scope.json`：冻结/真实reset/可观测初态/禁用专家/目标核验、进程闭合、删除范围。

原始HDF5/RGB、完整plans和大权重不在Git，绝对路径与SHA在主报告；需要这些外部资产才能重跑训练和物理回合。已耗尽机会不可重启，新实验须用新root与未使用family。详见[命令与条件](REPRODUCE.md)。

离线校验（不训练、不启动模拟器）：

```bash
.venv_isaacsim/bin/python research_docs/evidence/vitacformer_readout_20261129_01/verify_lightweight.py
```

各子目录`export_manifest.json`与`supplemental_manifest.json`记录源件/导出件SHA，顶层`SHA256SUMS`覆盖全部公开文件。8项聚焦测试已通过；离线脚本重算全部几何阶段、初态配对与三个合法配对区间。
