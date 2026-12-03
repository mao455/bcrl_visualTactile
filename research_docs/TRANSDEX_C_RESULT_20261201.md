# Tight-Insertion C：编码器架构迁移，未加载作者点云预训练权重

C 在已公开的固定32个 family 上已证实严格自主插入 **1/32（3.125%）**。其中合法完整自主 26/32，技术未完成 6/32，碰撞拒绝0；26完整例中1成功、25物理失败。未观测结局仍未知，不能把它们称为物理失败。前端实际完成60轮、12360次有效 optimizer/EMA 更新；后端实际完成60轮、48720次有效 optimizer 更新。两段均部署预登记末轮，没有根据评估成绩追加训练或选模。

| 部件 | 本机部署权重 | SHA-256 |
|---|---|---|
| C 前端末轮 EMA | `/home/CNS2025331827/docs/bc+rl_RSS/outputs/visuotactile/run/transdex_C_20261201_01/C/training/best.pt` | `cc77d0e532ac92b3b6396f8ea3dc73d0719b4e8602e3f55fbbea97678a8330b9` |
| C 后端末轮 | `/home/CNS2025331827/docs/bc+rl_RSS/outputs/visuotactile/run/transdex_C_20261201_01/C/backend/B/training/best.pt` | `ff6801066eeade412ded2d62f92ffbc5eab3fe51acafe678bfa28bd8d959071a` |

完整恢复态位置、大小与 SHA 见 [权重清单](evidence/transdex_C_20261201_01/checkpoint_manifest.json)。大权重、原始 RGB-D、完整 numeric 和 nominal 缓存留原机。

## 结果和解释

| 策略 | 严格插入 | 持稳12拍 | 持稳且近60mm | 首次进15mm | 原生首子目标 |
|---|---:|---:|---:|---:|---:|
| C 本轮实跑 | 1/32 | 16/32 | 10/32 | 6/32 | 5/32 |
| B 历史冻结 | 6/32 | 26/32 | 21/32 | 15/32 | 10/32 |

持稳：两物理子步均至少两指力>0.1N、物体高于第24–47拍高度中位数20mm，连续12控制拍，最早第47拍；近孔采用 stage0 原生关键点最大距离≤60mm。15mm门与原生累计10次命中首子目标分别报告，累计并非连续。

唯一已证实成功为family291131026，347控制拍。最终状态分布为 {'post_first_subgoal': 4, 'without_stable_hold': 21, 'technical_unknown': 6, 'strict': 1}：`post_first_subgoal` 是末拍已完成至少一个原生子目标，`without_stable_hold` 是末尾12拍不满足同一持稳屏幕；CSV另列整段最高达到阶段，避免把曾经近孔误写成最终仍近孔。技术未知为008–011和014–015后缀6例；前4例numeric不完整、动作状态不明，后2例累计6次纯启动仍未完成。完整自主子集成功率为 1/26，只描述该子集。

合法匹配配对 n=26：C独胜 1、B独胜 4、同成 0、同败 21。C−B 差 -11.54个百分点，配对 bootstrap95% [-26.92, 3.85]个百分点，保守精确95% [-37.60, 18.62]个百分点。这是完整合法子集的配对，技术缺失限制其代表性。原32中未知结局全按最坏/最好补全时，C成功率识别范围为1/32–7/32（3.125%–21.875%），C−历史B差范围 [-15.625, 3.125]pp；不能用将未知当失败的二项区间冒充物理成功率区间。所有逐例成功、最终失败阶段、最高达到阶段、首子目标和重试见 [CSV](evidence/transdex_C_20261201_01/final32/per_family.csv)。

原自定最多3次启动尝试的初次汇总为0/32已证实成功、8完整、24技术未知。超时外层owner结束后，另起session的内层worker/monitor曾残留；后续出现RAM reserve准入失败。19个精确C自有孤儿进程已回收，外部进程未操作；原 `children_reaped=true` 外层回执不能证明当时整棵进程树已退出，纠正证据见 [回收登记](evidence/transdex_C_20261201_01/audit/orphan_cleanup_registration.json)。修复仅发生在C监督脚本，原在线生产源码SHA保持。20个从未初始化完成、没有case目录/reset准入/提交动作的family追加登记最多3次纯启动恢复，超过原自定3次上限，是明确的流程偏离；模型/32名单/物理/评分均不变。4个已有case目录但不完整numeric的机会保守按动作状态不明保留，不重跑。初次汇总、所有原尝试、恢复登记和恢复逐例均同时公开，不用恢复抹去原失败。原用户授权的是32个C物理自主机会及技术重试，恢复没有增加family或重复已完成/不明物理机会。最终共55个worker尝试：13次完成双lane批次、14次启动超时、2次无进展超时、26次RAM reserve准入失败；另有1次训练family线上预检，单列且不进入32分母。

本轮复评的是公开 B32，不能声称新盲测。共30例取得实际reset准入及历史B/C可观测初态核验，全部通过，其中4例随后技术未完成；最终26例完整自主的初态比较均通过。首动作前实际读回物体/孔XY和有符号位移约[-93.4007,+35.7254]mm，原生 reset、碰撞准入和逐 family 噪声种子保持。跨运行浮点内核、批量并发、接触物理隐状态并未证明精确等同；不把独胜解释为单次精确因果反事实。B 本轮没有新运行或更新。

## 作者、B和C方法对照

| 项目 | TransDex论文 / 固定作者示例 | 原 B | 本次 C |
|---|---|---|---|
| 来源范围 | [论文v2](https://arxiv.org/abs/2603.13869v2)，[固定作者提交](https://github.com/LFGfg/TransDex/tree/a4151879701bfb85a45447fa6d99fea07dd8c7dc)。论文研究透明物体倒水/摇瓶/转杯；示例rotate_cup | 历史 Tight-Insertion plus_corrected24/B | 本机 Tight-Insertion；迁移范围止于感知特征，沿用B动作策略 |
| 相机 | 论文两台RealSense D435，腕部/工作台；示例README称D435i；作者Hz未核实 | fixed_high、fixed_side、活动wrist_rgbd三台448×252 RGB-D | 相同三台原始RGB-D，每帧真实内外参与腕位姿 |
| 深度/坐标 | 作者融合两点云至机器人基座、ICP、FPS；局部手坐标裁剪 | metric depth网格与DINOv2 RGB patches | Isaac optical-Z米，ROS相机坐标反投影至机器人基座；仿真精确标定不增加ICP；原始全场彩色点与掌周局部点分别保留 |
| 点输入与采样 | 示例局部1000×3、全局1000×6、触觉位置50×3；组64、邻32；作者目标触觉点120 | 每视图384×18×32 DINO与2×18×32深度 | 同1000局部/全局；有效像素序号固定等间隔选点，作者局部Group仍FPS/KNN；掌裁剪[-.20,-.20,-.12]到[.30,.20,.30]m，仅observed q/FK |
| 触觉 | 每指指尖12×6、指腹10×6 PaXini三轴阵列；密集taxel FK | 五指三轴合力、FK/旋转、有效位和时间戳 | 五指顺序食/中/环/拇/小；每指真实world/local力、身份与FK区域位置；不伪装成阵列接触点 |
| 点云模块 | PointEncoderXYZRGB、MaskPointTransformer，384维，局部12层/6头 | 冻结DINOv2 ViT-S/14＋训练视觉读出512 | 直接执行作者两点编码类；局部/全局2×384→2×128 tokens→独立512视觉读出；作者CUDA pointops由同类Torch FPS/KNN/index替代，FPS首点0 |
| 力与融合 | ForceEncoder1阵列CNN；MiniPointNet；六轮空间self-attention、力query cross-attention | 原FingerTactileEncoder→64 | 20维/指真实数值输入共享20→128→384替代阵列CNN；作者MiniPointNet及六轮attention参数/方程，显式有效mask；384→64＋原接口递归 |
| 规划感知边界 | 作者空间分支含触觉位置 | G00只读视觉和机器人历史 | G00局部点选取和512读出均不接触觉；触觉位置只在60Hz后端；禁止真值物体/孔位/阶段/未来触觉进入编码与决策 |
| 预训练 | 示例引用pretrain_pointencoder/ckpt.pth；论文用点云重建预训练 | 冻结DINOv2有独立大规模预训练历史 | 作者正式release/tree和本机未找到可加载点云权重；作者模块匹配预训练键0，固定种子从零；不是等预训练预算比较 |
| 物理/采样 | 作者论文/示例真实采样Hz未核实，不从3帧推Hz | 物理120Hz；相机60Hz、触觉120Hz | 相同；每60Hz拍保留两个真实触觉子步，当前camera曝光时刻与有效位可查 |
| 可见窗口/记忆 | 示例3观察步、8预测步；毫秒跨度与跨窗部署记忆未核实 | 当前和前2个视觉控制帧（33.33ms跨度）；机器人13拍（200ms跨度）；持续GRU；后端32拍past feedback | 视觉和机器人窗口相同；触觉融合当前及前5真实120Hz样本（41.67ms跨度），再加持续64维记忆；窗口有效mask及episode reset清空 |
| 调度/动作 | rotate_cup默认臂MLP、手扩散；6维末端pose＋16手关节示例；论文7DOF臂＋16DOF手。8预测步不换算本机Hz | 5Hz扩散H24，执行前12槽后重规划；60Hz Transformer每拍提交29维绝对关节target rad | 完整保留B调度/29关节顺序/队列/投影限位/执行反馈；H24覆盖400ms、commit12约200ms；后端始终60Hz |
| 解码和反馈 | 作者差异化臂/手动作头，非本机动作复现 | G00 DP＋Transformer纠正，当前/历史执行target和nominal计划 | 相同；编码器特征替换不增动作头/执行器 |
| loss | 作者点云重建与对比预训练；下游臂/手动作预测，示例arm_ratio.6/hand_ratio.4 | 原动作目标、合法mask、掌FK动作几何项；后端FY投影loss及原regularizer | 同B；继承的FK动作项不等于新增掌内姿态aux，没有额外几何预测头 |
| 初始化/冻结 | 示例点云预训练True、force预训练False，601epochs/batch32，不能作为本机预算 | 当轮登记起训父本与训练后的冻结B不同 | 兼容非编码器参数从真实B起训父本复制，新点/力模块固定seed；前端阶段全部C前端训练，后端冻结C末轮前端，力/融合和原后端训练 |
| 数据/训练 | 作者独立真实透明物体任务数据；本机不使用 | 256训练/6验证，含24条正确布局示范 | 完全相同family、标记、统计、mask、采样/重复、noise、学习率与有效batch；学生前缀只供历史；仅合法专家动作段监督 |
| 预算/选择 | 示例601epochs、pred8/obs3；作者有效更新总数未核实 | 前端60/12360、后端60/48720，另30轮对照不在此列 | 完成前端60/12360、后端60/48720；两段固定末轮，无额外30轮 |
| 参数 | 作者整体策略参数量未实测，不混同感知模块 | 前端72,770,109、后端756,581，不含独立冻结DINOv2 | C前端95,662,813、后端13,152,517；逐模块复制/初始化/训练清单见证据 |

作者模块源码：[FusionNetwork.py](https://github.com/LFGfg/TransDex/blob/a4151879701bfb85a45447fa6d99fea07dd8c7dc/policy_ws/src/VTFusion/src/FusionNetwork.py)、[数据](https://github.com/LFGfg/TransDex/blob/a4151879701bfb85a45447fa6d99fea07dd8c7dc/policy_ws/src/VTFusion/src/VTFusion_dataset.py)、[示例配置](https://github.com/LFGfg/TransDex/blob/a4151879701bfb85a45447fa6d99fea07dd8c7dc/policy_ws/src/VTFusion/src/config/config.yaml)、[training.py](https://github.com/LFGfg/TransDex/blob/a4151879701bfb85a45447fa6d99fea07dd8c7dc/policy_ws/src/VTFusion/src/training.py)。作者原FusionNetwork.py有一处缩进语法错误，本地仅在AST加载前精确修复这一行，保留固定原源SHA；不复制作者动作头。实际调用和替换见 `visuotactile/transdex_author.py`、`transdex_models.py`。

| 差别或合同 | 本机代码 / 固定证据定位 |
|---|---|
| 标定、活动腕相机、基座变换与掌裁剪 | [transdex_geometry.py](../visuotactile/transdex_geometry.py)、[原始点准备](../tools/transdex_c.py) |
| 实际作者类、源SHA及Torch FPS/KNN适配 | [transdex_author.py](../visuotactile/transdex_author.py)、[来源锁](evidence/transdex_C_20261201_01/audit/source_lock.json) |
| 独立视觉512、五指力投影、逐轮融合64及有效mask | [transdex_models.py](../visuotactile/transdex_models.py)、[固定配置](../configs/transdex_C.json) |
| 原B前端消费者和60Hz后端 | [continuous_vision.py](../visuotactile/continuous_vision.py)、[native_dp.py](../visuotactile/models/native_dp.py) |
| C实际批量派发、原提交与反馈接口 | [transdex_controller.py](../visuotactile/transdex_controller.py)、[gpu_batch_controller.py](../visuotactile/gpu_batch_controller.py)、[完整命令审计](evidence/transdex_C_20261201_01/audit/execution_chain.csv) |
| C末轮nominal/特征缓存、真实合法mask | [transdex_cache.py](../visuotactile/transdex_cache.py)、[池清单](evidence/transdex_C_20261201_01/data.json)、[最终源SHA](evidence/transdex_C_20261201_01/audit/final_source_sha_verification.json) |
| 预算、采样、学习率与末轮绑定 | [正式作业](evidence/transdex_C_20261201_01/training_job.json)、[前端学习率](evidence/transdex_C_20261201_01/matched_learning_rates.json)、[后端deck](evidence/transdex_C_20261201_01/backend_deck.json)、[两段权重](evidence/transdex_C_20261201_01/checkpoint_manifest.json) |
| 原32名单、逐例技术恢复与进程回收偏离 | [原登记](evidence/transdex_C_20261201_01/evaluation_registration.json)、[恢复登记](evidence/transdex_C_20261201_01/startup_recovery_registration.json)、[全尝试](evidence/transdex_C_20261201_01/audit/all_attempts.json)、[终核](evidence/transdex_C_20261201_01/audit/final_closeout.json) |

## 数据、初始化和训练可复核性

源池 `plus_corrected24/B/state_data/data.json` SHA `ea94f44454601ab772901176e1ba9248ebafe00364de5a15bb197d453a6908aa`；归一化 SHA `779baae89d0b06cddc26d5b1e7b77239e9776c1f29cda31ab0bfaabd96124117`。262条源RGB-D全量逐文件核验后反投影，缓存是原始点，不是可替代源RGB-D的DINO/numeric逆变换。旧未位移记录的真实标记保持；256训练/6验证的family切分未更改。

起训B前端 SHA `dd1ed3f62df3d0801497299dac0fe076d76e3b171d44842c31f31ac26ae501fb`，后端 `aa3f91e9328ad92e19f862b48ea823cf9782359a6001d96859d91d1de2b17f27`，均恢复且逐SHA核验；它们不是历史6/32部署B。历史冻结B前端 `1f5da2b8d6d6c97e8b0cd7ce758f0493e287f486e0021bf73dfefe7a2197b4d9`、后端 `5b2b919dcc9f8a3911fab3aed9173431c44a0b96b79b04c2fe2ea3a5e9cf44aa`。各模块复制、初始化与实际训练清单见 [前端初始化审计](evidence/transdex_C_20261201_01/frontend/C_initialization.json)、[参数表](evidence/transdex_C_20261201_01/module_parameters.csv)及后端configuration。

前端沿原B完整两轨迹B2均值动作目标；每轮412次visit、206成功更新，AdamW betas(.95,.999)、weight_decay1e-6，原登记逐轮LR与EMA power.75。后端沿原4轨迹deck、32tick TBPTT、128合法监督tick窗口、AdamW1e-4起步/weight_decay1e-4和原逐轮LR，812更新/轮。所有仍训练的模块都在当时参数下前向；C前端末轮后才冻结并重建自己的nominal/512视觉/384空间输出。断点/弃用尾步见各阶段checkpoint和日志，不把未进入部署谱系的调试更新算作年龄。

训练/验证曲线在前后端证据目录的完整JSONL/JSON、CSV和PNG中。[前端曲线](evidence/transdex_C_20261201_01/frontend/curves.png)、[后端曲线](evidence/transdex_C_20261201_01/backend/curves.png)。由实际部署末轮checkpoint重新读出的[合法曝光](evidence/transdex_C_20261201_01/terminal_effective_exposure.json)：前端60928合法tick、最少60个不同成功更新；后端60928合法tick、最少60个不同成功更新。后端finished.json中的selected_effective_exposure属于验证选择的epoch58，不能当作本轮末轮部署年龄。原流水线完成前端及262条自有nominal后，后端CLI因缺少必需的 `--job state --output` 在任何后端更新前退出；原失败、owner/monitor退出回执保留，独立 `backend_start_recovery01` 在同一原截止内接续未启动的后端，无训练重做或额外更新。验证最优载荷单列保留为 `validation_selected_not_deployed.pt`，部署 `best.pt` 显式绑定末轮 `last.pt`。严格重载C末轮两权重后，真实历史最终命令误差 `4.76837158203125e-07`rad、条件误差 `1.0728836059570312e-06`、reset后命令误差 `3.6135315895080566e-07`rad；力扰动下G00条件/计划误差均0。正式训练前的[真实点云运输门检](evidence/transdex_C_20261201_01/audit/real_geometry_transport_gate.json)中，固定视觉/机器人历史、只扰动力时后端融合特征最大变化0.1004278883；[完整B2动作目标门检](evidence/transdex_C_20261201_01/audit/full_B2_gate.json)及逐模块梯度/一次参数更新均有回执。这些disposable门检更新不进入正式谱系；调试通过后从登记父本正式启动，不以调试任务成功筛候选。

## 时钟、限制和复现

上述120/60/5Hz均为仿真时间定义，不是墙钟实时承诺。逐例native_inference_timing、wall_profile记录真实调用墙钟及仿真长度；[时延汇总](evidence/transdex_C_20261201_01/timing_summary.json)。CUDA异步区间和主机提交时间口径见原回执，不用Hz倒推GPU小时。本轮没有宣称持续实时控制或单encoder纯kernel耗时。

本轮15916个完整合法控制调用的主机墙钟中位数 14.860ms、P95 93.833ms；26例从入场到结果的重叠lane生命周期中位数 59.510s、P95 77.346s。这些调用包含点云/历史、每12拍的DDIM规划及后端，资源/环境/序列化排除范围按原回执，不是纯编码器benchmark。作者真实Hz仍未核实。

本轮有 15916 个完整合法控制拍，实际批量控制器逐拍后端次数与轨迹长度一致，两个真实物理/触觉子步保持；请求—应用最大误差 0.0rad，应用—两子步target最大误差 0.0rad。它们证明接口提交一致，不证明真实q跟踪精确。过原生子目标时任务会清零 `episode_length_buf`，因此完整例可超过601拍；未改原生计时器。owner可认证区间并集 7.4919小时，含等待失败，缺少原退出回执的owner另列，不能称GPU小时；精确回收后无本轮worker/monitor残留。没有清理或删除数据/模型路径，也未宣称释放空间。

这组成绩只能回答本机手、数据、分阶段预算与既有动作接口下已实际观测的C表现；技术未完成使完整32物理成功率仍未被完全观测。它不证明TransDex论文整套策略优劣，不隔离预训练、外层选点与传感器分辨率差异，也不构成泛化新留出成绩。A/B/V、封存其他留出和第二个新仓库没有新增机会或更新。未据终测成绩追训；任何进一步实验需另登记。

```bash
# 在原机C独立工作树，安装和源检出见方法登记
.venv_isaacsim/bin/python -m tools.tight_project train --job outputs/visuotactile/run/transdex_C_20261201_01/training_job.json
PYTHONPATH="$PWD" .venv_isaacsim/bin/python research_docs/evidence/transdex_C_20261201_01/terminal_reload.py
PYTHONPATH="$PWD" .venv_isaacsim/bin/python research_docs/evidence/transdex_C_20261201_01/evaluate_C.py
PYTHONPATH="$PWD" .venv_isaacsim/bin/python research_docs/evidence/transdex_C_20261201_01/startup_recovery.py
PYTHONPATH="$PWD" .venv_isaacsim/bin/python research_docs/evidence/transdex_C_20261201_01/closeout.py
PYTHONPATH="$PWD" .venv_isaacsim/bin/python research_docs/evidence/transdex_C_20261201_01/publish_report.py
```

以上命令用于审阅入口；原有限session和已消耗机会不可用同身份重新执行。恢复必须从C自己完整恢复态、同截止和未消耗机会继续，保留全部失败。公开仅适配代码、配置、中文报告、逐例CSV、原数值轻量指标输入与压缩回执；完整权重/原始传感数据留原机，未删除其他团队数据。
