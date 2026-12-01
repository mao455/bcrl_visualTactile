# 本轮逐拍V回退轻量证据

主报告：[中文报告](../../VITACFORMER_RETREAT_20261201.md)。模型更新0，执行候选0，留出8家族未派发。

- `study_registration.json`：6诊断/8封存开发、2017份元数据排除审计与因果交权规则。
- `all_trials.csv/json`：全部8个实际回合；R000未交权自主成功，R004实际专家救回。
- `analysis/*/summary.json,ticks.csv,command_geometry.npz`：完整逐拍几何、全29关节命令/双物理子步实测q、力、掌与物体位姿和自己的块锚点。
- `analysis/*/chain_tick*_arm.csv,hand.csv`：两例真实定位拍的全关节链，单位rad。
- `rescue_comparison.json`：两臂初态回读、交权前差异、速度/接触/队列，非完整隐藏状态分支。
- `development/`与`rescue/development/`：每次尝试JSON、轨迹、评分输入和压缩日志，包含2次动作前失败。
- `closure.json`与`owners/`：精确进程退出、模型/源码/归一化保护与墙钟。

所有tick为0-based控制动作；原生评分使用完成后的状态。专家建议含当前无延迟诊断转换和实际队列建议，分别命名。`command_geometry.npz`仅为诊断/复核，未输入策略。`held12`不是无滑移真值。

本机原始根：`outputs/visuotactile/run/vitacformer_retreat_20261201_01`。每回合完整`numeric.h5`、`plans.npz`与权重留本机，公开包不含大权重、图像和训练缓存。原有报告入口可从本机原始数据重算；公开包用`offline_check.py`复核已公开命令链，无需仿真。

公开CSV统一使用LF换行；数值与本机原始CSV一致，最终发布字节SHA见publication_manifest.json。
