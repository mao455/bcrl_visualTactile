> 2026-12-01 退役更新：本报告科学成绩保持历史身份。旧V参数及恢复/暂停副本、专属派生RGB与records已按新一轮明确授权实删；SHA只是身份，不是权重备份。当前模型、逐路径删除证据及清理后重载见 [逐拍执行报告](VITACFORMER_EXECUTION_20261130.md)。

# 作者 ViTacFormer 两头读出对照：Tight-Insertion 原机闭环复现

实际 root：`/home/CNS2025331827/docs/bc+rl_RSS/outputs/visuotactile/run/vitacformer_readout_20261129_01`。两组均完成 **60轮、28,560次有效更新**，使用各自固定末轮权重；三策略新32家族的已证实严格插入结果如下。技术未知保留分母，开发成绩不混入终测。

|策略|已证实严格成功/32|合法完结|动作前碰撞拒绝|技术未完成|
|---|---:|---:|---:|---:|
|作者公开版（首层）|0/32|32|0|0|
|末层读出版|0/32|32|0|0|
|冻结B（完整DP＋Transformer）|4/32|32|0|0|

已证实成功数不把技术未知当物理失败；未知结局造成的总体比例范围为各策略 `[已证实成功/32, (已证实成功+技术未知)/32]`，这是结局范围，不是抽样置信区间。无自动晋升或后续追加训练。

|合法配对差（左减右）|共同合法family|胜/负/同成/同败|差pp|配对bootstrap95% pp|保守精确95% pp|
|---|---:|---|---:|---|---|
|作者公开版（首层）−末层读出版|32|0/0/0/32|+0.0000|[0.0000, 0.0000]|[-12.7976, 12.7976]|
|作者公开版（首层）−冻结B（完整DP＋Transformer）|32|0/4/0/28|-12.5000|[-25.0000, -3.1250]|[-31.4207, 9.9509]|
|末层读出版−冻结B（完整DP＋Transformer）|32|0/4/0/28|-12.5000|[-25.0000, -3.1250]|[-31.4207, 9.9509]|

上述只比较该对策略均合法完结的家族，排除碰撞拒绝与未知；方法、固定seed和退化限制见后文。

|策略|持稳12 tick|持稳且原生stage0关键点≤60mm|原生15mm门|累计10次首子目标|严格插入|
|---|---:|---:|---:|---:|---:|
|作者公开版（首层）|11|1|0|0|0|
|末层读出版|10|1|0|0|0|
|冻结B（完整DP＋Transformer）|25|17|12|7|4|

阶段诊断仅来自各策略表中合法完结的回合，不给未知轨迹填零结局。held12要求双物理子步各至少2指>0.1N且物体高于24–48 tick中位高度20mm，连续12控制tick；最早判定tick47。近孔60mm采用原生stage0关键点最大距离，不能改称物体中心XY距离；首子目标为原生累计10次，不是连续10次。完整逐例数据见 [per_family.csv](evidence/vitacformer_readout_20261129_01/final32/per_family.csv)。

新32的96次真实100mm布局均通过，最大误差2.25524599662e-07m；96个跨策略可观测初态配对均通过，最大分量差9.53674316406e-07（位置m/关节rad等按各字段单位）。298份冻结源文件及三策略权重在评估后身份保持。两套V各32次timeout；B为4次严格成功、27次timeout、1次fall。

## 实现、输入与验收

工作区从 `c0a14672975e80b13b9a5fac09087c9dade2a0eb` 接续，使用独立输出目录，没有复制项目或建立平行工作树。作者只读提交固定为 `d94788272b5f5e18a80bf62e3e5d51e7d2581d77`，保留 Apache/DETR 许可证。训练实调 `third_party/vitacformer/policy.py::ACTPolicy`、`detr/models/detr_vae.py::DETRVAE`、`detr/main.py::build_ACT_model_and_optimizer` 和抽取的 `imitate_episodes.py::forward_pass`；项目层负责有限 job、真实样本梯度累积、持久恢复和记录。实际反向传播位于 `visuotactile/vitac_training.py::train` 的 `(value['loss']*weight).backward()`，随后每 128 个真实锚点调用一次作者 AdamW 和其依赖的余弦调度器。正式模型、损失与优化器各只有一套实现。逐文件 SHA、完整上游差异和命令到反传的链条在证据 `source_extractions.json`、`upstream_changes.patch` 与 `REPRODUCE.md`。

两头共同读取 `decoder_readout=0`（公开版第一层）或 `6`（末层第七层），配置写入 checkpoint 并在部署加载时核对。作者逐层中间结果的 `[0]` 确实是首层：教师/预测触觉两阶段中，首层版第 2–7 层任务梯度为零，扰动这些层不改动作与触觉输出；末层版七层均有任务梯度，扰动末层同时影响两个输出。这里说的是任务梯度，不宣称 AdamW 权重衰减下这些参数完全静止。原 attention 算子的默认权重计算行为恢复为固定上游版本，以保持同权重/RNG 的算子 parity。

唯一池为 `outputs/visuotactile/run/tight_full_curve_20261127_01/plus_corrected24/B/state_data/data.json`，SHA `ea94f44454601ab772901176e1ba9248ebafe00364de5a15bb197d453a6908aa`。256 条训练、6 条验证，24 条正确布局示范已在训练中；每轮 60,928/1,843 合法锚点。三路真实 RGB 为 fixed_high/fixed_side/wrist_rgbd，180×320；6 帧 10Hz 的真实 29 维位置；18 帧 30Hz 的五指局部三轴力，拼接相对窗口首帧的差值成为 30 维。真实力通道顺序为食、中、环、拇、小，与本机接触 body 列表和旧原始数据相同；只纠正误写名称，未交换数值或其统计。没有补造相机、力矩或物体/孔位输入。

每块预测 100 个 60Hz 动作槽，标签为 `u_expert[t+k]-q_t`，单位 rad。学生前缀仅供历史，交权过渡两 tick 和非法尾部不监督。18 帧未来触觉含当前帧，采用自己的有效位；教师分支非法槽使用模型预测，不注入伪标签。损失保持作者置零后全张量取均值的 `动作L1+10KL+触觉L1` 尺度。统计仅拟合训练 family，训练/验证/在线共用；每张量仅归一化一次，原归一化 SHA `46073ef3719feacbdf7f0146b1f5a6340a55b895556e1759a75932b03551b7fa` 完全保持。

小验收使用完整专家、真实交权后缀和短尾样本，从原始时钟独立核对输入、合法位与首末动作槽；同一时刻经在线策略得到的实际张量与离线逐项最大差为零。在作者原生 4 相机、58 动作、348 本体、120 触觉维数的全有效 batch、同权重/dropout/潜变量随机种子下，原始作者与适配代码的动作、触觉、L1、KL、总损失最大差均为零。梯度验收的两个真实单手调试优化步及吞吐探针的权重均丢弃，不计正式训练年龄。不同触觉/动作时钟的独立 mask、非法教师槽替换等兼容差异单列。

部署复用作者 `InferencerV3.action_aggregate` 的精确未装饰 AST，保留动作块对齐、冷启动重复补齐及指数权重；并非重新写一个近似平均。每块先用自己的 `q_t` 反归一化并还原绝对目标，再聚合、原生投影和执行。每 6 个控制 tick 规划，60Hz 控制、120Hz 物理；reset 清空历史。臂和手均消费聚合后的目标，作者 `/raw` 仅诊断。0.001rad/tick 单关节斜坡第 0 tick 为 `0.04656069725751877`rad，旧聚合为 0，第 96 tick 历史填满；正式控制器与作者计算最大差 `2.2351741790771484e-8`rad。

冻结旧 V 的四个已登记开发回合（28851006/28851000 ×旧/作者聚合）全部合法完结，严格成功均为 0/2；旧聚合两例有持稳、作者聚合两例无持稳，均未达近孔/15mm/首子目标。真实保存块经各自聚合及原生投影后，臂/手实际提交和两个物理子步的执行器目标最大差 `3.427267074584961e-7`rad；同初态可观测位置最大差约 `2.38e-7`m，未声称隐藏物理状态逐位相同。这四例仅说明两个开发初态的启动影响，不是新终测收益。原有聚合只从固定 Git 历史读取用于这四例，正式代码已删除旧平均函数。

## 两次从头训练与恢复

两组共用同一 seed0 初始 state_dict：ResNet18 ImageNet V1 初始化，其余参数新初始化；独立重建后逐张量精确相同。初始文件 SHA `e1a8cdf2c73d212af901196b28456ad63a35d321601363516dd363ee4f720b3b`，ImageNet 源 SHA `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`。解析后的配置唯一差异为读出层 0/6；60 轮乱序哈希、数据、增强、RNG、优化器、调度和评估规则一致。

两组各 60 完整遍历、每轮 476 次有效 batch128 更新，总计 28,560；显存采用 microbatch16 ×8 的真实样本加权累积。每个合法锚点各恰好 60 次成功 optimizer-step 访问。第1–45轮教师触觉 21,420 步，第46–60轮预测触觉 7,140 步。架构为 ACT/CVAE、共享 ResNet18、4 编码/7 解码层、8头、宽512、前馈3200；AdamW 主 LR1e-4、骨干1e-5、weight_decay1e-4，1000步 warmup、全程余弦。两组固定末轮，未用验证误差或新终测挑选 checkpoint；60轮只是本次匹配预算，不冒称论文插入实验预算。

预测阶段占 25% 更新，但实际主 LR 步和仅占全程的 **2.6706694086%**：全程和1.428，预测阶段和0.03813715915，两组逐步相同。每轮验证均使用 prior z=0 和预测未来触觉（KL=0），原始60点曲线、逐更新实际 LR/阶段和曝光回执公开；教师后验训练误差与部署验证误差含义不同。末轮首层动作/触觉验证L1为0.2202262/0.20734395，末层为0.21845504/0.21088134；这些离线数值不能替代自主插入成绩。

首层版在用户要求暂停后恢复，保留暂停、旧失败和明确恢复授权记录。最终从 durable22600 更新的 model/AdamW/scheduler/RNG/采样位置/coverage 继续；66条已尝试但未进入该持久状态的尾部更新单列、剔除并重做，不加到28,560中。末层版一次完整训练。`complete.wall_s` 对首层只覆盖最后恢复 attempt，不代表整轮墙钟；总时长以 owner 区间与闭合审计为准。训练后未追加更新或按终测调整模型。

## 预登记评估与技术恢复

新32为291130000–291130031；通过既有 registry/训练/验证/开发/历史终测元数据排重，特别排除已打开291129000–031。旧封存64本轮未读。每个新 family ×首层/末层/B各一次，共96个唯一自主机会，技术启动每机会最多3次，无家族替换。原生timeout/fall、动作前碰撞准入拒绝均不补跑；技术未知保留分母。部署采用预测未来触觉与z=0，禁用专家、动作后验、真值几何及未来观测输入；冻结B保留原完整DP＋Transformer、5Hz规划，与两套V的10Hz形成整套策略参照。

每回合首动作前读回实际 reset，核验插入件相对未位移基准的XY差约[-93.4007,+35.7254]mm，孔位符合登记。初态检查覆盖可观测位姿、q/qdot、速度和执行器目标；跨批配对不声称隐藏状态完全相同。每次尝试的计划、初始化、实际布局准入、碰撞证据、逐tick轨迹、命令和结局均保留。

三策略同波的开发启动连续停在原生SimulationContext.play初始化，前三次均按登记300秒上限回收，未执行学生动作。随后在新32打开前登记 `physical_batch_amendment.json`，每物理批最多2个lane，按每个策略机会独立累计原有与新尝试，上限仍3次。第一个开发family已耗尽，不追加；第二个开发family原attempt01在编排修复时提前中断并计入三策略各自第一次。恢复后两新V在28851000各合法timeout一次，冻结B另波评估。此技术编排修复没有改模型、控制、初态或成功标准，也未证明三lane就是底层挂起原因；调试器附加被本机ptrace设置拒绝，未绕过或更改系统设置。

主表报告严格成功已证实数/32、合法完结、动作前拒绝和技术未知。三组差异仅在该对策略均合法完结的共同family上计算，列胜/负/同成/同败与百分点差；95%区间为family配对bootstrap200000次、seed20261129，同时给出Bonferroni同时精确二项不一致概率界。全零bootstrap退化不能证明等效；技术未知不能按物理失败解释。

## 已登记开发轨迹的失败定位

28851006的三策略开发机会均在三次启动后技术未知，不补跑。28851000的两新V均601 tick原生timeout：首层无持稳；末层于0-based tick133达到持稳，但二者均未进入60mm/15mm/首子目标。最早可观察缺口分别在持稳形成前和持稳后的运输阶段，尚未进入精插入阶段。指令、投影后命令、执行器目标、实际q和物体高度的逐tick数值公开；两策略瞬时q−命令平均绝对差约0.00751/0.00972rad，最大0.23809/0.22100rad。目标提交核验与实际运动跟踪是两件事，不能因为目标提交误差小就声称实际运动精确。没有同状态专家反事实，不能把这些开发例或零成功直接归因为某个网络层、聚合器或感知瓶颈。

## 本机权重与恢复资产

|资产|绝对路径|SHA-256|
|---|---|---|
|作者公开版（首层） epoch60.pt|`/home/CNS2025331827/docs/bc+rl_RSS/outputs/visuotactile/run/vitacformer_readout_20261129_01/first/training/epoch60.pt`|`ba3f8a508dbac1a2298af26dec4b1bd9101a8dc567e7f8514058965bbc7f88d6`|
|作者公开版（首层） resume.pt|`/home/CNS2025331827/docs/bc+rl_RSS/outputs/visuotactile/run/vitacformer_readout_20261129_01/first/training/resume.pt`|`4cb621850c8f6177e7575f6d137ec4f152f47af633fc43f001ceae3572f4bbdb`|
|末层读出版 epoch60.pt|`/home/CNS2025331827/docs/bc+rl_RSS/outputs/visuotactile/run/vitacformer_readout_20261129_01/last/training/epoch60.pt`|`e26f8ab5cbb18da4cfed019c93267520ea37fcaad914990e45fc9109c71df6a2`|
|末层读出版 resume.pt|`/home/CNS2025331827/docs/bc+rl_RSS/outputs/visuotactile/run/vitacformer_readout_20261129_01/last/training/resume.pt`|`d0dae2b32e18effb9d14c14bf84ca1a2d4ed3ff373ce5da0388f147ea4825988`|
|共同初始参数|`/home/CNS2025331827/docs/bc+rl_RSS/outputs/visuotactile/run/vitacformer_readout_20261129_01/initial_state.pt`|`e1a8cdf2c73d212af901196b28456ad63a35d321601363516dd363ee4f720b3b`|
|旧V，仅聚合开发诊断|`/home/CNS2025331827/docs/bc+rl_RSS/outputs/visuotactile/run/vitacformer_migration_20261129_01/training/epoch60.pt`|`841a3e8d931d65fc8bee287364dcba9398f934dba2143652bdf283b4bdf99f98`|
|冻结B frontend|`/home/CNS2025331827/docs/bc+rl_RSS/outputs/visuotactile/run/tight_full_curve_20261127_01/plus_corrected24/rear60/B/training/best.pt`|`1f5da2b8d6d6c97e8b0cd7ce758f0493e287f486e0021bf73dfefe7a2197b4d9`|
|冻结B backend|`/home/CNS2025331827/docs/bc+rl_RSS/outputs/visuotactile/run/tight_full_curve_20261127_01/plus_corrected24/rear60/B/backend/B/training/best.pt`|`5b2b919dcc9f8a3911fab3aed9173431c44a0b96b79b04c2fe2ea3a5e9cf44aa`|

大权重、完整恢复状态、原始HDF5/RGB和全量plans留原机；公开包仅含轻量数值和源码。

## 闭合、保留与发布

实际科学墙钟17.8411小时，认证owner区间并集17.6954小时；两者均含等待/失败，不是GPU小时。共11个科学owner的完整/失败/退出回执与缺口逐项列在closure_audit.json；原生worker和本轮监控/编排均已回收。不能从区间并集宣称持续占满GPU或零外部干扰。

历史train_first_recovery02缺少monitor退出回执，具体退出时刻不伪造；当前按本轮精确身份检查确认无活跃自有进程。全轮90次物理worker尝试，其中新32为82次（64次完成批次、18次达到登记启动上限），不是82个独立自主机会。96个机会分别有70个一次、18个两次、8个三次启动；每机会均未超过3次。

本轮只删除保留文件中被替代的四个旧函数实现，整份跟踪文件删除为0；旧历史实现仍可从c0a1467读取用于指定开发对照。原400、262真实源轨迹、所有正式A/B、旧V与两新权重均保留；262源本轮全SHA复核一致。上轮967路径/47.780186GiB清理不再累计，本轮派生缓存保留，不虚报空间释放。

交付目标仅为公开大仓 `mao455/bcrl_visualTactile` 的既有 `feature/tight-state-foundation` 普通推送，无force/upstream。推送URL已核对；提交与事后远端回读回执由原机保存，最终回复给出实际提交SHA。第二仓持续零访问/零写入，作者仓只读。

[证据索引与离线复核](evidence/vitacformer_readout_20261129_01/README.md)；[实际命令与重建条件](evidence/vitacformer_readout_20261129_01/REPRODUCE.md)。公开训练曲线：[首层](evidence/vitacformer_readout_20261129_01/first/training/learning_curves.png)、[末层](evidence/vitacformer_readout_20261129_01/last/training/learning_curves.png)。
