# 当前研究：A1 / A2 / B（2026-12-08）

当前分支 `feature/tight-state-foundation`。A0 和 FP 已退役；下方旧 A/B 章节只保留溯源，不是当前启动指令。新入口为 `tools.tight_a1a2b`，实时证据在 `outputs/matched_a1a2b_20261208/`。本次代码发布仅包含源码、配置、测试与轻量说明；数据、权重和缓存留本机。封存终测保持关闭，不追加采集。

- A1：29 维到达状态规划；通过原始 SHA 严格复用核验的 A0 几何前端。全新后端唯一命令基准为真实前目标 p，执行 `P(p + span*r)`，计划与命令统计独立。
- A2：58 维联合 x0 `[实际命令 y, 到达状态 z]`，两半独立统计与关节损失；FK/手几何只监督 z。后端只读预测 y，与 B 共用命令控制公式。
- B：保护原 60 轮前端与 60 轮完整后端；修复历史后在独立运行版本重新评估。

三组基本比较保持原 125/6；A1 后端从头 60，A2 前后端从头各 60。固定后端 10/30/60、4 训练＋32 已打开开发初态。基础闭合后，同一冻结合格历史 B 纠偏池补前端 8／完整后端 60，不新增机会。新增有效池为 5 条 B 历史／715 有效拍；与基础合并 130/6、26880 有效训练拍。旧混合池补训权重仅作原身份溯源。

```bash
# 有限真实数据验收（独占 owner、隔离权重）
OMP_NUM_THREADS=2 .venv_isaacsim/bin/python -m tools.tight_a1a2b acceptance
# 验收与数据审计通过后正式接续；恢复使用相同命令
OMP_NUM_THREADS=2 .venv_isaacsim/bin/python -m tools.tight_a1a2b formal
```

`status.json` 记录实际子进程与吞吐；`launches/` 为每个子进程记录加载前源码 SHA、参数和时间，避免把磁盘后续修改冒充常驻进程版本。`acceptance_matrix.json` 只表示短训、严格恢复、记录历史回放及有限原生接线，绝不表示正式训练完成。`base_data_audit.json` 与 `historical_pool_audit.json` 记录真实 HDF5、有效掩码、源拍权重与数据身份。生产禁用未过命令误差门槛的批量编码。

历史基础记录中部分被屏蔽学生前缀的 z 为占位值；所有有效监督 z 已逐值核对 transition/diagnostics_after，历史观测仍取实际传感器。未修改基础输入或扩大监督掩码。

以下为原交接的历史说明。

---

# 当前研究：严格匹配的 visual_history_a / visual_history_b

FP 已按 2026-12-07 指令永久退出本轮调度；保留一个第106轮/43354更新的完整恢复状态和既有数值评估，不再训练、评估或采集 FP。旧 `tools.tight_formal` 调度器拒绝启动。

A 完全复用已完成 B 的网络与初始化。A 只改前端到达状态标签及其原有系数的 FK/手几何监督；B 目标和正式配置保持。两组 H12/K3、DDIM16，当前87维本体、独立三时刻视觉读出、完整反馈主干一致。前端逆重叠加权后按全训练池有效源拍归一；几何只读训练的 after-transition 上下文，绝不进入模型条件。辅助几何使用各阶段半数唯一源拍和逆包含概率，种子绑定轨迹/轮次/访问，恢复后不重复重置。B 后端原有目标和优化方法直接复用；A 后端的动作统计仍为实际执行命令。

```bash
cd /home/CNS2025331827/docs/bc+rl_RSS
.venv_isaacsim/bin/python -m tools.tight_ab_audit
.venv_isaacsim/bin/python -m tools.tight_matched_ab
```

统一 owner 使用独占锁，检查遗留子进程。按最新指令，`external_gpu_policy=concurrent` 允许与跨手测评共用 GPU，立即启动本项目任务，不修改跨手进程；不使用目标利用率 sleep。检查 `outputs/matched_ab_20261207/status.json` 获取实际任务、更新、耗时和训练阶段剩余时间。工程失败不会被记成物理失败或成功；修复后用同一命令恢复，已完成且身份一致的阶段跳过。完整训练、验证、扩大自主评估和一次共享 DAgger 均由该入口串联，B 基础权重不重训。

2026-12-08 控制历史修复：下一拍后端 robot178 的 116:145 使用环境 `position_requested_rad`，缺回执时使用已投影并提交的命令；145:174 使用 `target_after_rad`。回执复制后保存，接管覆盖和多 lane reset 有回归测试。验收直接调用 `observe_execution`，不再重写历史或复制 lane 计划。A 的配置损失权重、`geometry_commit` 已接入实际计算，当前系数及模型架构保持，零系数会关闭对应辅助梯度。

旧 `expanded/` 和 `evaluations/` 结果属于 `proposal_history_v1`；修复后结果写入 `expanded_issued_v2/` 并绑定 `issued_receipt_history_v2`，选择与配对拒绝混用版本。存在 `issued_history_repair_hold.json` 时，同一 owner 入口自动执行修复队列：先复测 A/B 固定60轮和 B 前端60轮，再补齐阶段评估并恢复剩余 B 后端补训。原单轮 DAgger 的原始数据、采集父本与历史选择保持可追溯，不重采，不把修复后的新选择反写进旧采集来源。

只读复核命令：

```bash
.venv_isaacsim/bin/python -m tools.tight_ab_oracle_check --split train
.venv_isaacsim/bin/python -m tools.tight_ab_oracle_check --split validation
.venv_isaacsim/bin/python -m tools.tight_ab_loss_audit
.venv_isaacsim/bin/python -m tools.tight_dual_acceptance --config configs/visual_history_a.json --ticks 96
.venv_isaacsim/bin/python -m tools.tight_dual_acceptance --config configs/visual_history_b.json --ticks 96
```

真实26165/1843有效源拍的单拍审计：将完美 A 到达状态标签投影为命令，手部 MAE 分别为0.023659/0.023218rad；B专家命令标签投影误差为0。这是同一记录前目标下的标签代入诊断，不是策略闭环成绩。A状态输出与PD驱动目标有不同物理语义；完整反馈负责学习可执行命令，前端单独评估不能解释成状态预测精度。

两组各96拍的顺序离线/在线/双lane回放命令与历史逐值一致。训练用批量编码相对顺序编码约1.2e-6条件差，经DDIM后最大命令差A1.706e-4/B1.695e-4rad；此项单独报告，未通过2e-5的严格批量等价界限，不能称全路径零误差。加 `--require-vectorized-parity` 可显式执行该严格门禁。有限回放不替代完整自主复测。 固定一条真实示范的7个阶段样本、原EMA及固定扩散噪声审计显示：在归一化去噪输出处，FK位置/旋转加权梯度约为关节项的0.9–4.5%/1.6–3.8%，手几何约为0–2.4%。这是局部输出梯度，不是整网参数梯度或整体性能结论；未重新标定系数。

手动 A 入口（不要与 owner 并发）：

```bash
.venv_isaacsim/bin/python -m tools.tight_project prepare --method visual_history_a
.venv_isaacsim/bin/python -m tools.tight_project train --method visual_history_a
.venv_isaacsim/bin/python -m tools.tight_project train --method visual_history_a --resume outputs/visual_history_a/frontend.pt
.venv_isaacsim/bin/python -m tools.tight_project prepare --method visual_history_a --stage backend
.venv_isaacsim/bin/python -m tools.tight_project train --method visual_history_a --stage backend
.venv_isaacsim/bin/python -m tools.tight_project evaluate --method visual_history_a --full-episode --evaluation-cohort expanded --num-envs 2 --checkpoint outputs/visual_history_a/frontend.pt --backend-checkpoint outputs/visual_history_a/backend_epoch_0060.pt --evaluation-output outputs/visual_history_a/expanded_issued_v2/manual_final
```

扩大开发集为32初态，另4个训练初态；双方同批次顺序、事件/扩散种子和原生评分。后端10/30/60按严格成功数优先、阶段数打破平局、再选较早轮次；保留60轮。封存291203200–231继续关闭。预注册配置在 `configs/matched_ab_research.json`。

一次 DAgger 为每组相同8训练 family 机会；全部学生前缀与两拍交接保留但 mask=0，只接受真正执行且合法的专家后缀。合并去重后的同一训练池供两组使用，验证集不变。补训从各自最佳匹配策略开始，前端8轮、完整后端60轮；统一重置优化器、保留原归一化和前端EMA年龄。不会把开发轨迹加入训练，也不会自动第二轮。代码存在不表示所有实际阶段已完成；结果以状态、严格checkpoint身份和完整回合结果为准。

---

# Tight-Insertion 双线工程

本仓库是 [Play2Perfect](https://github.com/kushal2000/play2perfect) 的研究分支，当前入口用于 KUKA 7 + SHARPA 22 的 Tight-Insertion。环境、120 Hz 物理、60 Hz 控制、原生增益、限位、速度限制和评分保持原接口。安装参见 [Isaac Sim / Isaac Lab](docs/isaacsim_installation.md)，本机使用 Python 3.11 的 `.venv_isaacsim/bin/python`。其他机器人代码保留。当前授权为上方匹配 A/B 与一次共享 DAgger；FP 已取消，B 基础训练已完成，不重复训练。PPO 和封存终测不启动。

两种方法独立建模、训练、归一化和缓存，共用原始传感器读取与实际位置执行接口。所有新数据路径相对项目根解析；运行输出仅写入 `outputs/`。旧学生权重已删除，不能再原样回放旧学生。新 A 基础训练从头开始；共享 DAgger 补训继承各自最佳匹配策略。烟测权重不作为正式初始化。

## 输入与目录

```
configs/                         两线正式和 smoke 配置
visuotactile/dual_*.py            共用读取、时间索引、训练与执行边界
visuotactile/implicitrdp_fp/      FP 模型及上游许可、出处
visuotactile/visual_history_b/   B 前端、独立读出、完整反馈主干
models、isaacsimenvs、evaluation 原可用项目包（不另建仓库）
tools/tight_project.py           统一 prepare / train / evaluate 入口
tools/retained_sources/          经内容去重保留的独有历史源码，不是活动模型
data/current/                   本轮 manifest、真实观测/掩码与各自统计量
data/raw/                       保留的独有原始 HDF5，按内容 SHA 命名
data/provenance/                 原始清单、划分、接管与采集元数据
data/historical_*/              旧布局、数值及不完整来源，独立于本轮池
data/retained_catalog.json       原路径到保留文件映射、SHA、用途
assets/                         机器人、场景与必要标定
outputs/                        新运行输出；原封存终测区域保持原状
```

本轮清单为 125 条训练历史、41,886 历史拍、26,165 有效动作拍；6 条验证历史、1,843 有效动作拍。38 条训练历史从第 0 拍有监督，87 条仅接管后缀有监督；训练有 68 个不同 family。全部真实前缀进入历史，学生和交接拍 mask=0。每个合法动作起点均可训练，步长 1；标签窗口不越过控制段或有效性间断。历史旧布局和历史缺失来源不混入当前池。

`dual_data.Trajectory` 从 HDF5 读取图像、深度、时间、实测编码器、两次物理子步力及实际执行目标。`q[t]` 是命令前已到达的编码器；`u[t]` 是 `transition/target_after_rad`，已包含原采集链队列/限幅/EMA 的效果。部署用绝对位置接口及原可达域投影，不能再叠加臂增量、EMA 或队列延迟。新接口只执行当前槽，首拍不平均未来槽。

力为命令前最近已到达有效子步的局部净力，N，顺序食、中、环、拇、小；关节为臂7、拇5、食4、中4、环4、小5。缺失力清零并标无效，不从未来补齐。学生不读取真值目标位姿、奖励、阶段、seed 或教师内部状态。

审计命令直接打印结果，不生成实验报告：

```bash
.venv_isaacsim/bin/python -m tools.tight_data_audit --hash
.venv_isaacsim/bin/python -m tools.tight_storage verify --hash
.venv_isaacsim/bin/python -m tools.tight_retained_audit
```

最后一项会列出历史清单中原本已缺失的源；本轮 125/6 清单完整。保留的旧清单内容未改写，通过 `dual_data.path` 解析迁移映射；旧实验脚本不保证在已删除的权重与缓存上继续运行。

## implicitrdp_fp

依据 [ImplicitRDP](https://github.com/Chen-Wendi/ImplicitRDP) 提交 `ec03623bd5965435a53f6bcf1a2e857e2dff688a` 的 FP 分支移植，许可与文件哈希在 `visuotactile/implicitrdp_fp/vendor/`。使用公开 Flip 脚本的 ResNet-34/GN，三视角独立、从头训练；7 层、4 头、宽768 Transformer；单向 GRU 15→512→768，保留逐时刻前缀 token。动作自注意力与快力交叉注意力均因果。

RGB `[2,3,3,252,448]` 等比缩至224×126，上下各补49；慢输入为 r−1、r 的 RGB/q29/F15，共298×768 token。H16/K6，每槽44维为 `u[r−1+i]−q[r]` 和 `F[r+i]`。块内共享慢条件与初始噪声，每拍按最新力前缀重新 DDIM5 去噪，执行槽 `1+j`，只加一次刷新锚点 q[r]。r=60 使用59/60帧、槽1；t=65 槽6；t=66刷新。槽0不作为实时预测成绩。

平方余弦100级、v_prediction、clip_sample、input perturbation0.1；AdamW 主1e−4/视觉3e−5、betas(.95,.999)、weight decay1e−6；cosine、warmup2000、EMA power0.75。正式600轮、有效batch64、microbatch64（显存资源允许时整批更新），未缩模型。损失是有效槽和通道上的 v 目标 MSE，分母为整个有效 batch 的 mask 总数；动作29与力15分别记账。统计量只来自训练集。

这是 FP 的任务移植，不是最佳 VRR 或原论文插孔实验复现。原10Hz改60Hz，同 token 数的物理跨度缩为六分之一；相机、手、命令语义、缺失/接管掩码、letterbox 均不同。保留公开旋转/色彩增强；旋转 expand 后缩回，避免裁掉侧面。作者实机额外跳两拍未照搬。

FP 本轮已取消；这里仅保留实现与移植差异说明，不再提供本轮启动、恢复或评估操作。

## visual_history_b

保留 DINOv2-S/14、原分辨率三路 RGB-D、U-Net256/512/1024、H12/K3、x0与DDIM16。显式视觉 `[t−12,t−6,t]` 每帧独立四查询读三视角144 token，依次拼成1536维；每个真实拍更新视觉GRU256。本体只用当前q29、qdot29、上拍实际目标29，共87→256；2048→512条件。13拍逐环境缓冲独立重置；缺历史显式无效，不复制当前帧。

后端另读 `[t−2,t−1,t]` 联合512维视觉，保留178维本体、两次120Hz触觉子步和原反馈记忆。先训练新前端，以匹配 EMA 在K3生成全部历史的名义计划，再从头训练完整反馈主干；没有近孔门或旧局部头依赖。前端阶段训练视觉读出/GRU/本体投影/U-Net，DINO冻结；后端阶段前端冻结，完整反馈主干训练。

B标签始终为实际 `u_expert[t+i]`。设源拍s在合法窗口出现次数为c_s，每槽权重w=mask/c_s。前端每个优化器更新的损失为
`L_batch = (63/26165) Σ轨迹 Σ窗口槽 w [0.5·mean_arm(e²)+0.5·mean_hand(e²)]`。e是训练集逐维affine归一化后的x0误差。每轮125条历史分63个有效batch（最后1条），尾批使用同一个分母；63个更新损失的均值严格对应全部26165个有效源动作等权。完整访问时每源拍窗口权重总和为1。这里描述clip/Adam之前的显式梯度系数，非线性优化器不能化成单次固定权重回归。旧轨迹等权目标的单拍权重最大/最小比为14.615，已修复。无FK已达位姿辅助损失。后端沿用全量fresh的可达域span归一化FY：`[(p−y)²+2(x−p)(p−y)]/span²`，p为理想可达区间投影；按臂手等权及有效动作拍归一化。梯度流入完整反馈主干，名义前端和真实历史分离；不是只训练局部MLP。

正式前端60轮、有效batch2完整轨迹、microbatch128起点，AdamW1e−4、betas(.95,.999)、wd1e−6、clip1、EMA0.75。后端60轮、AdamW1e−4/wd1e−4/clip1；每步完整历史重算，无旧权重继承。与旧适配配置不同：从头训练、全合法起点、独立三时刻视觉、87维本体、完整反馈训练，非近孔局部适配。

```bash
.venv_isaacsim/bin/python -m tools.tight_project prepare --method visual_history_b
.venv_isaacsim/bin/python -m tools.tight_project train --method visual_history_b
.venv_isaacsim/bin/python -m tools.tight_project train --method visual_history_b --resume outputs/visual_history_b/frontend.pt
.venv_isaacsim/bin/python -m tools.tight_project prepare --method visual_history_b --stage backend
.venv_isaacsim/bin/python -m tools.tight_project train --method visual_history_b --stage backend
.venv_isaacsim/bin/python -m tools.tight_project train --method visual_history_b --stage backend --resume outputs/visual_history_b/backend.pt
.venv_isaacsim/bin/python -m tools.tight_project evaluate --method visual_history_b
.venv_isaacsim/bin/python -m tools.tight_project evaluate --method visual_history_b --stage backend
.venv_isaacsim/bin/python -m tools.tight_project evaluate --method visual_history_b --closed-loop --ticks 8
```

## 有限验收与恢复

正式配置和 `configs/*_smoke.json` 分离；有限测试显式加 `--config configs/<method>_smoke.json --max-updates 1`。恢复必须使用同一配置、源SHA、统计量、模型版本；禁止 strict=False。不存在缓存时从保留的原始数据自动重建，旧形状、时钟、DINO版本或前端权重不匹配会拒绝复用。前端变更后必须重建匹配名义计划并重新训练后端。

可选 `--compile-backend eager|inductor` 使用原位编译，保留 state_dict 名称；同一运行的 prepare/train/resume/evaluate 须一致传入。eager编译图路径有测试，Inductor加速尚未验收。多环境接口按lane维护完整独立状态，目前逐lane调用网络，不宣称批量加速或60Hz墙钟实时。

```bash
OMP_NUM_THREADS=2 .venv_isaacsim/bin/python -m pytest -q tests/test_dual_contracts.py tests/test_geometry_sampling.py tests/test_fresh_geometry_supervision.py tests/test_position_control.py tests/test_trajectory_batch.py tests/test_continuous_vision.py tests/test_offline_planning.py
.venv_isaacsim/bin/python -m tools.tight_dual_acceptance --config configs/visual_history_b_smoke.json --ticks 96
```

重放命令需要先生成对应烟测前端，B还需对应后端。验收权重已清理，正式运行不会继承烟测。短训、离线误差和有限接线检查均不是自主成功率或正式研究结果。

## 当前正式流程与完整开发评估

只使用顶部 `tools.tight_matched_ab` 单一调度入口。旧 FP/B 调度入口 `tools.tight_formal` 与旧报告 watcher 已禁用，不能用来恢复本轮任务。

```bash
# 读取实际状态，生成精简中文报告；只读训练/评估，不占用 GPU。
python3 -m tools.tight_matched_report
# 持续更新至 owner 完成或工程异常；进程有独占锁，不重复启动。
python3 -m tools.tight_matched_report --watch
```

报告覆盖写入 `outputs/matched_ab_20261207/report.md` 与 `summary.json`。它区分原8个开发初态和扩大32个配对初态，分别报告训练初态、非法初态、技术未知、固定末轮和最佳模型。预定后端10/30/60的扩大完整评估全部闭合、完整可恢复基础权重通过核验后，才允许一次共享DAgger采集。

训练快照严格绑定配置、数据、统计量与模型身份，后端额外绑定匹配前端 SHA；恢复使用原始随机状态、轨迹排列和优化器状态。阶段剩余时间根据真实更新耗时估计，不包括后续评估、缓存生成或外部资源等待。共享机器上的 GPU 利用率不等于本项目独占利用率。

完整回合使用原120Hz物理、60Hz控制、原生终止条件和严格评分。墙钟时延单独报告。扩散种子、初态、批次顺序和lane数固定；阶段结果不用于更改架构、学习率或追加搜索。偏离筛查只用于诊断或已授权训练采集，不进入学生网络。开发评估不保存训练HDF5，也不加入训练池。
