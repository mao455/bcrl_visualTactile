# ViTacFormer＋本任务逐拍执行适配：已闭合轻量证据

[中文报告](../../VITACFORMER_EXECUTION_20261130.md)。同一seed1末轮权重：最新60为5/32、作者10为0/32，冻结B6/32；两V各1启动技术未知保留分母。训练60/28560，旧参数/派生数据实删278路径、50.684818268GiB。

- `final32/per_family.csv`及`summary.json`：全部96唯一机会、五阶段、严格结局及合法配对区间。每批包含所有成功/启动失败/未知的JSON与压缩日志。
- `main_comparison.json`、`failure_stage_census.json`、`paired_closed_loop_divergences.csv`：主比较方向为latest60−author10；独立闭环分叉按基座平移校正。
- `execution_clock_and_command_audit.*`、`pooled_execution_timing.json`、`command_chain_by_case.csv`与各例`execution_steps.npz`/`sensor_query_timestamps.json`：实际前向次数、因果时钟、选槽重放、投影/实际目标/实测q，均rad/秒。
- `offline/old_first`与`offline/new_first`：24训练/6验证分列、真实专家未来块、逐层代表行与可重算数值；专家记录q不能称V反馈。
- `candidate/training`：逐更新压缩回执、60轮动作/触觉/KL与验证误差曲线、60928锚点覆盖表、末轮SHA。大权重和唯一原始HDF5/RGB留原机。
- `cleanup_before.json`/`cleanup_complete.json`：实际删除前SHA/inode/nlink/blocks及逐路径终态。旧V权重已删除；SHA不是备份。唯一历史结果仍保留，旧模型不可再加载。
- `postcleanup_reload.json`、`closure_audit.json`及`owners/`：清理后新V/完整B/262池与源SHA重载，以及全部worker/owner/monitor退出回执。

无图像、大权重、完整HDF5或完整plans。原机完整载荷绝对路径见报告/源清单；只读离线重算：

```bash
.venv_isaacsim/bin/python research_docs/evidence/vitacformer_execution_20261130_01/verify_lightweight.py
```

校验器核对SHA256SUMS、每例几何阶段、可观测初态、全部区间及主比较。不会训练或启动仿真；已耗尽机会不可重启。研究命令、缓存重建与删除后的复现限制见[REPRODUCE](REPRODUCE.md)。
