# 传感状态到冻结专家证据索引

主报告：[SENSOR_EXPERT_BRIDGE_20261202.md](../../SENSOR_EXPERT_BRIDGE_20261202.md)。本轮42个合法完整回合，8开发估计、2原生正控、16对冻结评测；全部严格成功。任务训练更新0，已闭合。

- `summary.json`：完整计数、逐初态配对、置信区间、分阶段误差与5个owner回收时间。
- `episodes.csv`、`episodes.json`：全部42回合与24个估计回合的详细误差、阶段/时延统计。
- `traces/`：24个估计回合逐拍误差、原生/估计阶段、关键点、拒绝更新、保持年龄。
- `episodes/`：逐回合原始结果、静态标定、实际初态、布局、元数据、原生指标输入；估计臂另含估计/真值/FK/实际actor/实际命令的压缩数值，可离线审阅。
- `registration.json`、`frozen16_registration.json`：开发/新16名单与执行源码和冻结专家SHA。
- `verification.json`、`interface_audit.json`、`source_boundary.json`：8167拍阶段/actor/命令核验、输入来源和固定先验审计、20项既有测试。
- `calibration_check.json`：8帧腕FK和renderer诊断、深度有效性。
- `sensitivity.*`、`registration_ambiguity.json`、`reinitialization_diagnostic.json`：开发101局部配准和同历史控制敏感性，仅诊断。
- `tracking_examples.png`、`development_views.jpg`：代表性失效/恢复曲线及真实渲染视图。
- `workers/`：5个有限session、计划、完成和回收回执。首个正控尚无source_freeze文件，不补造；正式冻结四份源码完整保留。

原始根 `/home/CNS2025331827/docs/bc+rl_RSS/outputs/visuotactile/run/sensor_expert_20261202_01`。原始numeric HDF5、稀疏RGB-D快照、rollout.mp4、初态导出和原始日志在本机；完整RGB-D没有逐拍存盘，不声称可离线重跑每一帧感知。首个pilot缺实际actor捕获及回调goal/time字段，正式16例没有此缺失。manifest以交付文件实际SHA为准。此目录未上传外部服务。
