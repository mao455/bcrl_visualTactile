# TransDex风格编码器 C：已闭合证据索引

C在公开B32基准已证实严格成功1/32（3.125%）：26例合法完整自主（1成功、25物理失败），6例技术未完成、0碰撞拒绝。唯一成功family291131026。6例未知为291131008–011及014–015；不能当作已知物理失败。原32物理成功率仍未完全观测，未知结局识别范围1/32–7/32。complete.json保留初版自动报告器的C_wilson95字段，它只把已证实成功数除32作机械计算；报告不将其解释为缺失物理结局下的成功率区间。固定末轮前端60轮/12360更新、后端60轮/48720更新，无后续追训或选模。

[中文报告](../../TRANSDEX_C_RESULT_20261201.md)并排说明作者、B与C的接口/预训练差异。[方法登记](../../TRANSDEX_C_METHOD_20261201.md)记录训练前来源、数据与预算。作者固定a4151879701bfb85a45447fa6d99fea07dd8c7dc；未获得作者点云预训练权重，属于架构迁移，B的冻结DINOv2预训练历史不同。

| 审阅对象 | 文件 |
|---|---|
| 原32机会及历史B6/32 | [evaluation_registration.json](evaluation_registration.json)、[历史B证据](audit/historical_B) |
| C最终32逐例 | [per_family.csv](final32/per_family.csv)、[complete.json](final32/complete.json)；每例metric_inputs.npz可独立重算阶段 |
| 初次失败汇总 | [initial_attempts_complete.json](final32/initial_attempts_complete.json)、[initial_attempts_per_family.csv](final32/initial_attempts_per_family.csv) |
| 明确的重试规则偏离 | [startup_recovery_registration.json](startup_recovery_registration.json)、[startup_recovery_complete.json](startup_recovery_complete.json) |
| 全55个worker尝试及进程回收 | [all_attempts.json](audit/all_attempts.json)、[孤儿登记](audit/orphan_cleanup_registration.json)、[回收结果](audit/orphan_cleanup_result.json)、[终核](audit/final_closeout.json) |
| 正式配置、池、来源 | [training_job.json](training_job.json)、[data.json](data.json)、[source_lock.json](audit/source_lock.json)、[末次源SHA](audit/final_source_sha_verification.json) |
| 前后端完整训练/验证曲线 | [前端CSV](frontend/curves.csv)、[前端图](frontend/curves.png)、[后端CSV](backend/curves.csv)、[后端图](backend/curves.png)，原JSONL压缩回执同目录 |
| 末轮权重及恢复态本机位置 | [checkpoint_manifest.json](checkpoint_manifest.json)、[末轮合法曝光](terminal_effective_exposure.json)、[逐模块参数](module_parameters.csv) |
| 线上重载、两子步及命令链 | [terminal_reload.json](audit/terminal_reload.json)、[execution_chain.csv](audit/execution_chain.csv)、[时延](timing_summary.json) |
| 文件身份 | [manifest.json](manifest.json)，不含自身，无权重/原始传感载荷；公开CSV仅统一LF换行，数值不变、原run文件不改 |

初次汇总8完整、24未知。外层超时未收回其他session中的子进程，后按精确身份回收19个C自有孤儿，未操作外部进程。仅20个经审计从未完成初始化/无reset/无动作的family追加最多3次启动（总上限由3改为6），这是事后启动恢复及明确流程偏离；保留所有原失败。008–011四个已准入但动作状态不明的机会没有重跑。恢复得到18例额外完整自主，014–015仍未知。不能用恢复后的汇总抹去初次0/32已证实成功或声称始终遵守原3次上限。

前端和262个nominal完成后，原后端CLI缺参，在任何后端更新前退出；独立owner仅接续未启动的后端。终态310在线源码SHA保持；30个reset和可观测初态核验通过；26完整例无重复家族，15916控制拍逐拍后端和两个真实120Hz子步一致。16个owner缺少原退出回执，终核逐项列出，不伪造退出时刻；当前没有C工作进程。认证owner区间并集7.4919小时含等待/失败，不是GPU小时。

本轮训练、评估及恢复均已闭合，不得用原session、32名单或本机命令重启已消耗物理机会。大权重、完整恢复态、原始RGB-D和完整numeric留原机，无数据/模型删除或释放空间声明。只允许按用户指令普通推送mao455/bcrl_visualTactile既有feature/tight-state-foundation，第二仓继续冻结。
