# A/B 本轮训练与完整自主结果报告 — 2026-12-04

本报告对应 `frontend_adapt12501`：同一 125 条训练历史上的原前端适配、匹配缓存重建、局部后端学习，以及 A/B 各 16 个完整自主开发机会。依用户最后指令，本轮完成后停止；不接续新的训练、采集、在线 PPO、新基线或封存最终评估。此前已闭合实验保留在[全阶段报告](AB_NEXT_STAGE_20261203.md)与[逐组开发矩阵 v9](evidence/ab_next_stage_20261203_01/development_matrix_v9.md)。

本轮严格完整自主结果为 **A 0/16（0.00%）、B 1/16（6.25%）**。分母包括全部登记机会，非法初态与技术未知另列；阶段通过不算完整成功。这些是反复使用过的开发初态，不是独立终测，不能据此估计泛化成功率。80–90% 研究目标没有实现，未晋升或覆盖原正式 A/B。

| 角色 | 旧开发 8 | 较新开发 8（已打开） | 全部机会 | 合法完整 | 非法初态 | 技术未知 |
| --- | --- | --- | --- | --- | --- | --- |
| A | 0/8 | 0/8 | 0/16 | 15 | 1 | 0 |
| B | 1/8 | 0/8 | 1/16 | 15 | 1 | 0 |

任务为 Play2Perfect / Tight-Insertion 的 KUKA + SHARPA 抓取、搬运、对准、紧配合插入，在原 Isaac Sim/PhysX 执行环境内完成全回合。没有在硬件机器人上作性能验证。权威工作区为 `/home/CNS2025331827/docs/bc+rl_RSS`，发布分支为 `origin/feature/tight-state-foundation`，目标仓库为 [mao455/bcrl_visualTactile](https://github.com/mao455/bcrl_visualTactile/tree/feature/tight-state-foundation)。

前期已完成的关键对照如下，仅用于交代本轮 A H24/K6、B H12/K3 的来源。下面每行旧开发组均为同一批反复打开的 8 个初态，不能跨行合并成功数，也不能将某行较高的小样本结果称为稳定收益。完整后续控制学习对照见逐组开发矩阵。

| 前期已闭合条件 | A 严格完整成功 | B 严格完整成功 |
| --- | --- | --- |
| 旧 H24 权重，K12 / 200 ms | 0/8 | 1/8 |
| 旧 H24 权重，K6 / 100 ms | 2/8 | 0/8 |
| 旧 H24 权重，K3 / 50 ms | 1/8 | 1/8 |
| 匹配 K 后端 8 遍；A K6 / B K3 | 2/8 | 1/8 |
| 真正 H12 前后端 8 遍；A K6 / B K3 | 0/8 | 3/8 |

本轮选择依据是上一冻结输入缓存对照已完整闭合：A 0/16、B 1/16，近孔 60 mm 到 15 mm 之前仍有大量失败。将此前仅用于局部后端学习的实际执行数据用于原前端的有界适配，再重建下游输入并训练局部头。这同时改变前端与其匹配局部后端，是完整策略对照，不能把差异单独归因于前端。[事前决定与边界](evidence/ab_next_stage_20261203_01/frontend_adapt12501_learning_decision.json) 固定了预算、数据、参照、初态和停止点。

训练数据保持 125 条训练历史、6 条验证历史：训练共 41,886 个真实历史拍，其中 26,165 个实际执行监督拍、18,242 个中心门正值监督拍。125 为历史条数，不能称 125 个独立初态 family。最新 7 条真实纠偏后缀贡献 1,182 个执行标签，其余 118 条提供 24,983 个标签；本轮没有新增采集，也没有加入未执行教师建议。学生前缀和交权过渡继续作为真实历史，监督 mask 保持；全部标签单位权重。原六条验证历史不进入优化器，完整历史拟合中的验证监督拍为 1,843。

| 项目 | A | B |
| --- | --- | --- |
| 前端语义 | q_reached[t] = q[t+1]，保留原几何监督 | u_expert[t]，实际专家绝对目标命令 |
| 预测 H / 提交 K | 24 / 6 | 真正 12 / 3（非截取 H24） |
| 扩散采样 | DDIM16 | DDIM16 |
| 前端训练 | 8 完整遍 / 504 AdamW / 504 EMA | 8 完整遍 / 504 AdamW / 504 EMA |
| 实际轨迹访问 | 1,000 | 1,000 |
| 每个执行标签的不同更新曝光 | 8，未覆盖 0 | 8，未覆盖 0 |
| 重叠未来目标槽 | 410,392 | 209,320 |
| 局部头训练 | 60 完整遍 / 10,852 更新 | 60 完整遍 / 10,852 更新 |
| 正梯度 / 零梯度更新 | 8,935 / 1,917 | 8,935 / 1,917 |
| 局部训练监督曝光 | 1,569,900；各标签 60 个不同更新 | 1,569,900；各标签 60 个不同更新 |
| 原后端核心更新 | 0，所有继承张量逐值冻结 | 0，所有继承张量逐值冻结 |
| 最终固定选择 | milestone_epoch_8.pt + comparison_epoch_60.pt | milestone_epoch_8.pt + comparison_epoch_60.pt |

前端以原 EMA 权重开始，fresh AdamW，lr=3e-5，betas=(0.95,0.999)，weight_decay=1e-6，梯度裁剪 1，EMA power=0.75；冻结 DINO，原动作、本体和几何 affine 保持。前端每批两条完整历史，尾部 singleton 保留；目标槽重叠次数不当作不同更新曝光。局部头为中心门控 MLP 197→256→256→29，共同初始化，AdamW lr=1e-4、weight_decay=1e-4，四源分组、32 拍块、固定 128 监督拍 loss 分母，只优化六个新增参数张量；门正值资格不证明每个标签单独有非零梯度。

前端变化后，A/B 分别重新生成全部 131 条匹配 nominal 历史，绑定新前端 SHA、H/K/DDIM16。局部训练显式复用冻结父本产生的 197 维输入、29 维 raw 和实测门，每角色缓存 125 条 / 41,886 帧 / 38,032,488 bytes；验证缓存数为 0，部署仍运行完整控制器。原修复估计器、原生执行器和动作语义保持。[完整训练审计](evidence/ab_next_stage_20261203_01/frontend_adapt12501_local_training_complete.json) 包含所有最终身份和实际年龄。

真实 CUDA 门禁用 622 帧实际新历史完成加载、两次丢弃短更新、初始 raw/继承状态、零门状态保持及串行/批量缓存对照。A/B 计划最大差约 9.54e-7 / 1.07e-6，mask 和 cursor 逐值相同，不能称全部 FP32 算术逐值相同；临时更新全部排除正式学习年龄。B 的 H12 加载核验 195 个张量精确继承、零未匹配、未截取输出。

以下权重均保留本机。用 `R = outputs/visuotactile/run/ab_next_stage_20261203_01` 解释路径；后端文件含冻结核心与已学局部头，必须与本行前端成对加载。

| 角色 | 组件 | 本机路径 | SHA-256 |
| --- | --- | --- | --- |
| A | 前端 | `R/frontend_adapt12501_local_A_e60_attempt01/A/training/milestone_epoch_8.pt` | `977c2675edaf6ffb460d753ea6d512d02ca006cb425c44684dbeb1ca4eece5fa` |
| A | 后端 | `R/frontend_adapt12501_local_A_e60_attempt01/A/backend/A/training/comparison_epoch_60.pt` | `d6d01bd145fbcfa9c153fcbdf39d6b95ce18e8581b863f9200f1534b5dac0d54` |
| B | 前端 | `R/frontend_adapt12501_local_B_e60_attempt01/B/training/milestone_epoch_8.pt` | `e7af10b4a0acd0de3e7415c30aa8336342df6838afa295e256840fd7d8f6c902` |
| B | 后端 | `R/frontend_adapt12501_local_B_e60_attempt01/B/backend/B/training/comparison_epoch_60.pt` | `491e1d38984134c24e1f688829859fbea4bbda396be0499360750ea4eed930cf` |

| 角色 | 继承组件 | 本机路径 | SHA-256 |
| --- | --- | --- | --- |
| A | 原前端 | `R/matched_h24_e08_recovery01/A/training/best.pt` | `244ebfd5ad6a6081ed89a99d4b51c3844e476c30d0cc04eacf75c9aed5a9888e` |
| A | 原后端 | `R/matched_h24_e08_recovery01/A/backend/A/training/comparison_epoch_8.pt` | `fd12801eb4a7570772d9a331542c0503e5a94c48555cdd8ea4beb9bbdddbc76d` |
| B | 原前端 | `R/h12_b_k03_e08_attempt01/B/training/best.pt` | `6ef79f8271fae807c0aedf28c250b278de81f86e0140ce77acdc057213ff9033` |
| B | 原后端 | `R/h12_b_k03_e08_attempt01/B/backend/B/training/comparison_epoch_8.pt` | `1450237fcda321e2748844f829b6c249a8a5b78d85e91cf4c33115f32674439a` |

参照是 `frozen_feature_training01_local_{A,B}_e60_attempt01` 的完整策略：同 125/6 池、同局部初始化与 60 遍训练、同冻结输入缓存计算，但前端未做本次适配。其 A/B 后端 SHA 分别为 `0e591872dab039a03b24937c6e49be9666232772edc5fef508d1105a16db5927` / `8cb89a3368252ad234971e23b2a4f19b9598d22fddea0ae6f2b5b9c9124b5207`。这是对照参照，不代表历史最佳或已晋升。

训练源位于 `R/sensor_takeover01_attempt01/learning_data_attempt01/{A,B}/state_data`；A/B data.json SHA 为 `72818b159c8943a62227cca2d4181b71b111b48778fca302efcf4134870be9dc` / `1b46bad2fcf60bf0bdd056506cb71b5d36590f6b3555270a48fddcb4e1ccfd6e`。A 前端 affine SHA 为 `b62c366d37bb554cf88cc970d40fd84ce79b304d6b306c2735925bba2a7e0c34`，B 前端及命令后端 affine 为 `779baae89d0b06cddc26d5b1e7b77239e9776c1f29cda31ab0bfaabd96124117`。几何缓存为 `R/sensor_geometry_sensor_takeover01_v1`，各训练 registration 保存估计器、标定、资产、归一化和依赖 SHA。

时间均为北京时间。两路训练从 2026-12-04 14:38:18 到 2026-12-04 15:04:31，owner 区间并集 **26.225 分钟**；完整自主评估从 2026-12-04 15:04:48 到 2026-12-04 15:21:07，并集 **16.305 分钟**。从训练启动到两路评估全部退出的实际跨度为 **42.818 分钟**，上传与文档收尾另计。实测替代此前 30–60 分钟学习、15–25 分钟评估的估计。

| 角色 | 前端阶段分钟 | 131 条匹配缓存分钟 | 局部训练 wall_s/60 | 197 维缓存准备秒 |
| --- | --- | --- | --- | --- |
| A | 12.194 | 4.504 | 8.188 | 14.674 |
| B | 12.417 | 4.533 | 8.103 | 13.548 |

上述子阶段计时口径不同，缓存准备可能落在 setup 而不在局部 wall_s 内，不能简单相加替代 owner 并集。owner 并集包含加载、门禁、匹配缓存、验证、保存与等待，不是 GPU 小时；两路并行也不把各自用时相加。上一冻结输入缓存对照的全链训练从 15.906 分钟降至 8.837 分钟，观测比值 1.800；共享机器不同时段且包含等待，只说明该整轮观测，不是独立 GPU kernel 测速。本轮增加前端学习和重建缓存，26.225 分钟不能与上一仅局部训练直接计算加速比。

完整自主开发使用旧组 `291203000–007` 和已打开较新组 `291204000–007`，各组 A/B 成对；原资产、100 mm 布局与原生成功标准保持。每个合法机会从抓取开始运行至原生完整成功或失败结束，专家禁用、不用真值决策，无前缀接管或人工插入。碰撞初态不替换，物理失败不重跑；预登记仅允许动作前启动技术恢复，本轮实际启动重试数见下表。

| 角色 | 合法成功/合法完整 | 动作前启动重试 | 成功初态 | 配对胜/负/同成/同败 | 保守配对 95% 差值区间 pp |
| --- | --- | --- | --- | --- | --- |
| A | 0/15 | 0 | [] | 0/0/0/15 | [-25.33, 25.33] |
| B | 1/15 | 0 | [291203007] | 1/1/0/13 | [-35.57, 35.57] |

配对统计只使用两策略都合法完整的机会；严格机会成功率仍保留非法与未知分母。可观测初态共 30 对，27 对逐值相同、30 对在 1e-5 容差内；不等于 PhysX 隐藏状态精确重放。保守区间基于配对不一致项的同时精确二项界，小样本与反复开发选择限制均保留；不使用退化的零宽 bootstrap 区间宣称确定性。

| 阶段 | A 计数 | B 计数 |
| --- | --- | --- |
| 持稳至少 12 拍 | 9 | 7 |
| 持物到孔旁 60 mm | 6 | 4 |
| 到达原生 15 mm 门 | 1 | 3 |
| 达到首个子目标 | 0 | 3 |

相对同 125 池的冻结前端完整参照，A 仍为 0/16，B 仍为 1/16。B 的参照成功初态 291204005 在本轮失败，本轮成功 291203007 在参照中失败；成功总数持平且原成功保留 0/1。持稳计数 A 由 11 降至 9、B 由 12 降至 7；持物到 60 mm 计数 A 由 11 降至 6、B 由 12 降至 4。本轮没有建立完整任务收益，不能用离线拟合下降掩盖抓持和搬运阶段的退步；这些小样本计数也不构成单项因果解释。

| 最终阶段分类 | A | B |
| --- | --- | --- |
| 未达到稳定抓持 | 6 | 8 |
| 已持稳、未到 60 mm | 3 | 3 |
| 近 60 mm、未到 15 mm | 5 | 1 |
| 到 15 mm、未达首子目标 | 1 | 0 |
| 首子目标后仍未完整成功 | 0 | 2 |
| 非法初态 | 1 | 1 |
| 技术未知 | 0 | 0 |
| 完整成功 | 0 | 1 |

阶段是由完整回合数值轨迹作事后归类，可以说明失败集中在哪里，不能证明单一因果瓶颈。[全部 32 机会逐例结果](evidence/ab_next_stage_20261203_01/frontend_adapt12501_local_audit_v1/episodes.csv)、[自主审计与时延](evidence/ab_next_stage_20261203_01/frontend_adapt12501_local_audit_v1/summary.json) 保留全部成功、失败、非法与未知记账。

| 角色 | 统计拍 | 批步数 | 完整循环 p50 / p95 ms | 控制器 p50 / p95 ms | DINO p50 / p95 ms |
| --- | --- | --- | --- | --- | --- |
| A | 全部暖态 | 4329 | 169.72 / 281.68 | 92.54 / 214.14 | 16.71 / 39.98 |
| A | 含重规划 | 902 | 256.51 / 323.34 | 183.37 / 249.75 | 16.46 / 39.93 |
| A | 普通反馈 | 3427 | 153.22 / 219.29 | 84.67 / 145.73 | 16.85 / 40.03 |
| B | 全部暖态 | 4713 | 176.56 / 279.90 | 116.06 / 207.14 | 13.14 / 39.53 |
| B | 含重规划 | 2076 | 236.37 / 313.00 | 170.11 / 230.20 | 13.12 / 39.44 |
| B | 普通反馈 | 2637 | 140.18 / 202.08 | 75.72 / 130.83 | 13.16 / 39.60 |

前端仿真重规划 A=60/6=10 Hz（100 ms）、B=60/3=20 Hz（50 ms），后端反馈=60 Hz、动作=60 Hz、物理=120 Hz。上述 Hz 是仿真时钟频率；墙钟完整循环远高于 16.67 ms，未达到 60 Hz 实时。完整循环为本次观察到下一次观察，包含控制、渲染/仿真及同步；每个批步只计一次、全部活跃 lane 均超过 12 拍后才纳入暖态，含任一 lane 重规划的批步归入规划组。嵌套计时不能相加，双 lane 吞吐也不能当作单环境控制频率。

| 角色/组 | 近 60 mm 位置 P95 mm | 全程最大位置 mm | 全程最大旋转 ° | 最长陈旧拍 |
| --- | --- | --- | --- | --- |
| A/old8 | 0.6547 | 75.692 | 179.976 | 11 |
| A/fresh8 | 0.5439 | 375.579 | 101.306 | 6 |
| B/old8 | 0.6120 | 20.384 | 20.579 | 4 |
| B/fresh8 | 0.6443 | 21.490 | 21.105 | 4 |

以上估计误差使用事后真值评分，真值没有输入策略或门控；同拍条件与评分对齐。近孔分位数不能掩盖全程失锁、跳变或旋转大误差，也不能将全部控制失败归因于感知。[全程与近孔几何审计](evidence/ab_next_stage_20261203_01/frontend_adapt12501_local_online_geometry_audit.json) 保存各回合与重初始化事件。

离线拟合对全部 131 条完整因果历史各自重放：旧完整策略用旧前端自己的 nominal，新完整策略用新前端自己的 nominal；实际观测、执行标签、mask 和几何一致。未向旧策略强塞新前端计划，也不声称改变前端后远区命令保持。下表为执行标签上的手部命令 MSE（rad²），属于条件拟合，不是自主成功率。

| 角色 | 分区 | 执行标签拍 | 参照 MSE | 本轮 MSE | 相对变化 |
| --- | --- | --- | --- | --- | --- |
| A | 旧 118 训练 | 24983 | 0.0001195024 | 0.0001186083 | -0.75% |
| A | 最新 7 后缀 | 1182 | 0.0002035797 | 0.0001985998 | -2.45% |
| A | 固定 6 验证 | 1843 | 0.0001185369 | 0.0001187807 | +0.21% |
| B | 旧 118 训练 | 24983 | 0.0001369231 | 0.0001331696 | -2.74% |
| B | 最新 7 后缀 | 1182 | 0.0002362499 | 0.0002190386 | -7.29% |
| B | 固定 6 验证 | 1843 | 0.0001486485 | 0.0001487275 | +0.05% |

最新后缀的手部拟合略降，但验证没有一致改善，臂部误差也没有普遍下降。[完整 arm/hand/门区拟合](evidence/ab_next_stage_20261203_01/frontend_adapt12501_trained_fit_cpu.json) 提供完整数值，不把拟合收益解释为专家救回或闭环泛化。

![本轮实际训练与条件验证曲线](evidence/ab_next_stage_20261203_01/frontend_adapt12501_report/training_curves.png)

曲线来自实际逐更新/逐轮日志，[CSV](evidence/ab_next_stage_20261203_01/frontend_adapt12501_report/training_curves.csv) 与 [PDF](evidence/ab_next_stage_20261203_01/frontend_adapt12501_report/training_curves.pdf) 可复核。前端日志验证沿用原 teacher-forced DDIM16/commit12 诊断，不是部署 K6/K3 的闭环结果；局部后端验证使用匹配 nominal。A/B 语义和损失项不同，不能直接按 loss 大小排序策略；固定末轮选择没有按曲线最低点回选。

本轮结果限制明确：两个开发组都被反复打开；只有每角色 16 个登记机会；初态只代表当前很窄的扰动域；未做封存终测或真实硬件验证；共享机器墙钟不是隔离推理基准；训练标签与自主访问状态不同，离线拟合不能替代闭环。未证明可靠成功率提高，也没有达到 80–90%。原正式 A/B 与全部候选/失败/来源保持，最终 `291203200–231` 仍封存。

复核入口为 `.venv_isaacsim/bin/python`，环境 `PYTHONPATH=.:rl_games OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`。下列结果审计只读取原始证据并重写汇总文件，不启动物理或正式学习；原运行命令保存在逐作业 `project_job_started.json`、`plan.json` 和配置中，既有闭合 root 不得重跑。

本机 Python 3.11.15、PyTorch 2.7.0+cu128、CUDA build 12.8，GPU 为 NVIDIA GeForce RTX 4090 D（24,564 MiB）、驱动 590.48.01。[环境回执](evidence/ab_next_stage_20261203_01/frontend_adapt12501_report_environment.json) 与 [实际评估源码校验](evidence/ab_next_stage_20261203_01/frontend_adapt12501_report_source_verification.json) 可核对；A/B 各 363 项登记源码 SHA 保持。共用 GPU 上的无关进程未改动。

```bash
PYTHONPATH=.:rl_games .venv_isaacsim/bin/python outputs/visuotactile/run/ab_next_stage_20261203_01/staging/frontend_adapt12501/audit_complete.py
PYTHONPATH=.:rl_games .venv_isaacsim/bin/python outputs/visuotactile/run/ab_next_stage_20261203_01/staging/frontend_adapt12501/audit_trained_eval.py
PYTHONPATH=.:rl_games .venv_isaacsim/bin/python outputs/visuotactile/run/ab_next_stage_20261203_01/staging/frontend_adapt12501/audit_trained_geometry.py
```

训练及评估统一入口为 `python -m tools.tight_project {train,evaluate} --job <显式 JSON>`；本轮四份配置在 `configs/experiments/ab_next_stage_20261203/frontend_adapt12501_local_{A,B}_e60_attempt01.json` 与 `frontend_adapt12501_local_eval_{A,B}_e60_attempt01.json`。只记录复现配置，不授权再次派发；重新运行需要新指令、新 root 和有效 session。

发布内容包括本轮代码/配置、完整实际更新回执、压缩日志、轻量数值轨迹与结果、身份清单、训练曲线和本报告；原始 RGB-D、HDF5、视频、权重与大缓存继续留本机。[发布 manifest](evidence/ab_next_stage_20261203_01/manifest.json) 逐文件列出 SHA-256 和 bytes；数值 `.npz` 为轻量轨迹，不是原始图像。Git 历史与此前发布证据保留。

截至 2026-12-04 15:21:39，训练、评估、监控及本轮调度进程已退出；[进程闭合核验](evidence/ab_next_stage_20261203_01/frontend_adapt12501_process_closure.json) 与 [用户停止指令回执](evidence/ab_next_stage_20261203_01/frontend_adapt12501_stop_after_round.json) 已保存。未运行的在线 PPO 草稿仍只作为本机暂存，不代表训练或物理验收。本轮上传与交付完成后停止，无后续自动实验。
