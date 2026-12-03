# A/B 下一阶段阶段性证据

48 个旧权重 cadence 开发机会均已合法完成；匹配后端各 8 轮/918 新更新完成。匹配后端16个合法完整开发机会：A-K6 2/8、B-K3 1/8，成功总数没有增加。H12代码与109项检查完成，训练和独立终测尚未完成，不能称性能提升。

`cadence_audit/` 提供逐例成功、阶段、配对与真实时延；六个 cadence 目录包含逐回合结果、初态、布局、时间及原生指标输入。`matched_h24_e08*` 保留失败尝试、恢复后的缓存索引、配置、逐更新曲线、终态与进程回收回执。`local_model_manifest.json` 给出本地权重 SHA；权重、原始 HDF5、RGB-D 和视频留本机。

复核：`.venv_isaacsim/bin/python -m tools.ab_next_report`；重新导出：`.venv_isaacsim/bin/python -m tools.ab_next_delivery`。不要重新派发已消耗的旧策略机会或打开封存终测。
