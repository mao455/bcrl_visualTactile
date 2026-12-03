新增：真正H12完整学习与16自主开发闭合，A0/8、B3/8；一次B动作前启动失败与重试均保留。H12权重SHA/训练墙钟/逐例/时延见h12_*。传感几何候选仍在学习，不能称已改善。

# A/B 下一阶段阶段性证据

48 个旧权重 cadence 开发机会均已合法完成；匹配后端各 8 轮/918 新更新完成。匹配后端16个合法完整开发机会：A-K6 2/8、B-K3 1/8，成功总数没有增加。H12代码与109项检查完成，训练和独立终测尚未完成，不能称性能提升。

`cadence_audit/` 提供逐例成功、阶段、配对与真实时延；六个 cadence 目录包含逐回合结果、初态、布局、时间及原生指标输入。`matched_h24_e08*` 保留失败尝试、恢复后的缓存索引、配置、逐更新曲线、终态与进程回收回执。`local_model_manifest.json` 给出本地权重 SHA；权重、原始 HDF5、RGB-D 和视频留本机。

复核：`.venv_isaacsim/bin/python -m tools.ab_next_report`；重新导出：`.venv_isaacsim/bin/python -m tools.ab_next_delivery`。不要重新派发已消耗的旧策略机会或打开封存终测。

传感几何与等更新训练/32开发已闭合：详见sensor_audit、sensor_model_manifest和sensor_learning_walltime。纠偏16机会目前只发布预登记，不称已有恢复或新自主收益。H12继续训练真实加载回执与54回归记录一并保留。
