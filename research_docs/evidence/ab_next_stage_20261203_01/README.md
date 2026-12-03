最新：首轮并行前端于显存保留检查退出，A4轮/B5轮完整状态由新recovery01恢复；A26/B35尾步另存排除。4GiB阈值保持，空闲allocator回收显式启用，训练继续，尚无本轮60+60完结声明。

# A/B 下一阶段证据索引

本目录是持续更新的阶段证据，研究窗口截至12月5日13:18。旧H24六组cadence开发48例、匹配后端开发16例、真正H12开发16例、传感反馈/等更新32例均已闭合。最新真实纠偏16训练机会闭合，6救回后缀1160标签；新完整A/B各前端60轮与后端60轮正在并行运行，独立终测未打开。

- `cadence_audit`、`matched_audit_v2`、`h12_audit_v2`、`sensor_audit`：各组自主逐例、失败阶段、初态和真实时延。
- `h12_*`、`sensor_*`：实际训练、固定权重清单、完整开发、技术失败及回收。原始权重与图像不上传。
- `correction_round01_recovery01/audit`：16机会真实交权、独立标签/原生命中验证及6准入后缀；救回不算自主成功。采集初态配对文件未生成，限制公开。
- `correction_round01_recovery01/learning_data_attempt01`及`learning_cache_recovery01`：不可变数据身份、首次资源路径失败和独立恢复。78训练+6验证，固定原30归一化。
- `correction_r01_A_e60_attempt01`、`correction_r01_B_e60_attempt01`：本次60+60学习预登记及启动配置，当前尚无完成声明。

`manifest.json`逐文件SHA；`*_copy_receipts.json`保留本地来源。HDF5、RGB-D、大权重和视频按既有边界留本机，公开数值审计输入/来源SHA。不得重派已消耗机会，不读取历史封存终测。集中说明见`research_docs/AB_NEXT_STAGE_20261203.md`。
