# 复核与保留资产

权威项目`/home/CNS2025331827/docs/bc+rl_RSS`；本轮root`/home/CNS2025331827/docs/bc+rl_RSS/outputs/visuotactile/run/vitacformer_execution_20261130_01`。适配源码提交a2b8a17e，作者d947882只读。环境`.venv_isaacsim`，`PYTHONPATH=.:rl_games`。

已执行的有限job入口为：

```bash
PYTHONPATH=.:rl_games .venv_isaacsim/bin/python -m tools.tight_project train --job /home/CNS2025331827/docs/bc+rl_RSS/outputs/visuotactile/run/vitacformer_execution_20261130_01/owners/train_seed1_01/job.json
PYTHONPATH=.:rl_games .venv_isaacsim/bin/python -m tools.tight_project evaluate --job /home/CNS2025331827/docs/bc+rl_RSS/outputs/visuotactile/run/vitacformer_execution_20261130_01/owners/final32_01/job.json
```

这些是历史复现命令，不可在已耗尽session原地重启。新科学运行需独立root、有限session和未使用family以及新授权；本轮不追加。

无需大载荷的复核：`verify_lightweight.py`。原机只读的结果重算脚本为本目录`postphysics_numeric_audit.py`及报告方法；脚本原始运行位置在root，依赖外部原始HDF5及plans，不能直接在证据目录启动。`audit_and_export.py`还需要保留的新权重/恢复和数据records。

旧V参数已真实删除，旧模型的SHA不提供参数恢复。开发结果、原预测块数值与旧层级误差仍可核对。原机262唯一源/新records/新统计可重建已删RGB：

```bash
PYTHONPATH=.:rl_games .venv_isaacsim/bin/python -m tools.vitac_execution_study rebuild-cache --root /home/CNS2025331827/docs/bc+rl_RSS/outputs/visuotactile/run/vitacformer_execution_20261130_01
```

缓存重建会写约43GiB派生数据，本次只提供命令，未重建。在线推理不需要它。新epoch60与必要resume、固定B前后端、统计及原始源绝对路径/SHA分别见报告、`final32/freeze.json`、`postcleanup_reload.json`。
