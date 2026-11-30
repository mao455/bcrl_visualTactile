> 2026-12-01：旧V重量参数/恢复副本及派生训练缓存已实删；科学结果与本轻量包保留。SHA不是备份，旧模型不能再从该SHA直接重载。参见[新清理清单](../vitacformer_execution_20261130_01/cleanup_complete.json)。

# ViTacFormer 迁移复现证据

本轮已闭合：60轮/28,560成功优化更新；V严格成功0/32、冻结B4/32。每组28个合法自主完成、1个动作前碰撞拒绝、3个技术未知。不晋升、不追加训练或重启。原64终测未读，第二仓零访问/零写入；只向既有大仓目标分支发布。

- `deletions.csv`、`cleanup_summary.json`：实际705个历史路径删除（39代码/配置/测试、666旧记录/重复快照），独立inode释放4.509827GiB；独立清理提交8a286d26。
- `post_training_cache_retirement.csv/.json`：另删本轮262份派生RGB缓存，43.270359GiB；与历史项分开，本轮合计967路径/47.780186GiB，不累计此前清理。
- `pool_source_sha.csv`、`post_cleanup_raw_sha_audit.json`：262份真实源轨迹完整SHA两次一致；删除缓存后81,848,798,445bytes原始载荷仍全保留。
- `original400_open_audit.json`、`protected_model_open_audit.json`、`cleanup_acceptance.json`、`cleanup_native/`：原400可打开、正式A/B完整pair装载、正常入口实际100mm开发验收。
- `pool_data.json`：原B登记池manifest字节一致副本，SHA ea94f44454601ab772901176e1ba9248ebafe00364de5a15bb197d453a6908aa；256训练/6验证，未把400全并入。
- `data_contract.json`、`normalization.json`、`locked_config.json`：真实通道、合法mask/时间轴、仅训练family统计及正式预算。旧布局仍保留原标记，新增正确布局24条/7698合法tick。
- `adaptation_acceptance.json`、`live_offline_input_parity.json`、`preformal_review.json`、`throughput_profile.json`：真实短拟合/三头梯度、完整示范/交权/短尾在线离线输入一致、未来标签因果隔离、学习率调度与预算预检。调试权重未计正式年龄。
- `training/curves.json`、`updates.jsonl.gz`、`anchor_coverage.csv`、`coverage_summary.json`、`learning_curves.png/.pdf`：60完整遍历，60,928训练锚点每个恰好60次成功更新访问，45教师/15预测；1843验证锚点每轮完整先验预测评估，固定末轮。
- `evaluation_registration.json`、`final32/freeze.json`、`frozen_source_audit.json`：首个新观察前登记32家族、1525历史元数据无重叠、模型/归一化/源码冻结，293源终测后无漂移。
- `final32/per_family.csv`、`summary.json`：原始64机会、逐策略成功/阶段/终止/缺失、29个软件完结配对（含双方同次碰撞拒绝）。`analysis_supplement.json`单列28个合法完整配对、保守区间、p=0.125与逐调用时延；不将拒绝或技术未知写成完整自主失败。
- `development/`：原专家CPU/CUDA正控145/139tick严格成功，V/B各2例开发（0/2、1/2），原错和退出保持；开发结果未改模型。
- `development/`与`final32/`每个attempt：首动作前实际布局、可观测初态、源/模型身份、原生结果、trace、精确`metric_inputs.npz`、推理计时、压缩日志/启动栈；B小型sampler_rng起止pt仅随机状态，非模型。
- `operations/technical_attempts.json`及启动回收日志：53个终测worker尝试、24次初始化前未完成；23次>180秒提前精确回收相对登记1800秒上限的偏离，以及family00、开发和CUDA专家错误回收原回执。最多3次规则不变，无已完成物理结果重跑。
- `owners/`、`closure.json`：9个实际owner均退出；科学墙钟9.1433h、区间并集8.7804h，含等待失败而非GPU小时，56合法自主/2拒绝/6技术未知，所有53最终worker及科学进程已回收。
- `reproduction_assets.json`：原机最终/课程切换/完整恢复权重、pool numeric、记录、统计、原A/B/专家/DINO的实际路径和SHA。大载荷留本机，派生缓存可用prepare重建。
- `artifact_manifest.json`：本轻量包与主报告的最终SHA索引；两个`export_manifest.json`把逐例发布文件映射回本机源及SHA。

一次早期删除因证据快照父目录只读中断，初次370个已删路径的SHA未全部持久化；260个源码SHA从原Git blob恢复，剩110个旧监控/非选中权重SHA不可恢复。保留真实路径/inode/大小与中断记录，不伪造SHA。所有受保护数据与正式权重有完整核验。只临时改变本项目证据父目录的unlink权限并恢复，未chmod共享文件或修改归档。

逐例metric_inputs为无损数值摘取，导出时与保留的numeric.h5重新计算结果逐项一致。原始RGB-D、完整numeric.h5/动作计划、大模型和恢复态仍在manifest的本机源路径；公开小NPZ及小RNG状态须显式添加，不能因全局ignore遗漏。总结果以[主报告](../../VITACFORMER_TIGHT_REPRODUCTION_20261129.md)解释，bootstrap区间、精确保守界和技术未知须共同阅读。

本目录`artifact_manifest.json`是历史发布快照，路径身份对应当时提交；本次仅顶部退役提示更新，其当前摘要见新run的发布清单。
