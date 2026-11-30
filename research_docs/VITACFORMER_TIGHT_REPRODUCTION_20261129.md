> 2026-12-01 退役更新：本报告科学成绩保持历史身份。旧V参数及恢复/暂停副本、专属派生RGB与records已按新一轮明确授权实删；SHA只是身份，不是权重备份。当前模型、逐路径删除证据及清理后重载见 [逐拍执行报告](VITACFORMER_EXECUTION_20261130.md)。

# ViTacFormer 在 Tight-Insertion 上的公开实现迁移复现

本轮已闭合：先实删旧代码/记录并以独立提交`8a286d26cabd01c230d750fc3b1ef4b3245c554f`验收，再完成seed0的60轮/28,560次正式优化更新，最后冻结末轮与原B完成32家族64个自主机会。ViTacFormer已证实严格成功**0/32**，冻结B为**4/32**；两组各28例合法自主完成、1例动作前碰撞拒绝、3例技术未完成。新策略不晋升，不据终测追加训练、采集或选模。全部科学owner/worker/monitor已退出。

| 冻结策略 | 已证实严格成功/原始机会 | 比例；Wilson 95% | 合法自主完成 | 首动作前拒绝 | 技术未完成 |
|---|---:|---|---:|---:|---:|
| ViTacFormer，固定epoch60 | 0/32 | 0%；[0,10.72]% | 28 | 1 | 3 |
| B / plus_corrected24，原完整pair | 4/32 | 12.5%；[4.97,28.07]% | 28 | 1 | 3 |

原始分母固定为预登记32，不删除、替换或补充家族。表中区间按32个机会上的“已证实成功”指示计算；技术未完成保留未知物理结果，不解释成物理失败，也不能把上述区间当作无缺失的潜在自主成功率区间。仅看28例合法完整自主回合，V为0/28（Wilson95% [0,12.06]%），B为4/28（[5.70,31.49]%）；这是完整例分析，可能受技术缺失影响。

28个合法完整配对：V胜0、负4、同成0、同败24，V−B为−14.29个百分点；200,000次family配对percentile bootstrap（seed20261129）95%为[−28.57,−3.57]pp，同时给出保守精确二项不一致概率差界[−35.32,+11.22]pp，精确双侧不一致检验p=0.125。登记报告器原先按“软件完结”汇总29对，包含双方同一次碰撞拒绝：胜0/负4/同成0/同败25、差−13.79pp，bootstrap [−27.59,−3.45]pp、保守界[−34.26,+10.87]pp。原汇总保留在`final32/summary.json`，合法配对补充在`final32/analysis_supplement.json`。不能仅因小样本bootstrap未跨0就宣称可靠优越性；本轮没有新策略提升证据。

| 诊断事件（分别统计，非严格嵌套漏斗） | V | B |
|---|---:|---:|
| 持稳12个连续控制tick | 25 | 27 |
| 持稳且阶段0距孔≤60mm | 14 | 21 |
| 首次通过原生15mm门 | 6 | 14 |
| 原生累计10tick首子目标 | 6 | 13 |
| 严格完整插入 | 0 | 4 |
| timeout | 23 | 23 |
| fall | 5 | 1 |

事件来自各28个合法完整回合；另有各1个首动作前拒绝、3个技术未完成。持稳定义为两个120Hz子步均至少2指>0.1N、物体高于本回合tick24–47的中位高度20mm，连续12个60Hz控制tick，最早计tick47；近孔另要求阶段0原生keypoint最大距离≤60mm。首子目标使用任务原生累计10次确认，绝非连续10次。逐tick复算输入为每例`metric_inputs.npz`，诊断首tick为0-based，原生终止计数为1-based。V有6例达到首子目标仍均未完整成功；不能将任一辅助事件当作完整插入。

291129008、291129028、291129029各耗尽3次启动尝试，双方均未进入动作，留下6个技术未知机会。291129021双方被原生实时网格碰撞准入拒绝，均无学生动作；保留该原始机会，不换family。全组53个物理worker尝试中29个软件完结（含该拒绝波），24个在初始化前未完成；没有重跑已完成的物理结果。23次精确身份启动回收发生于184.76–244.28秒，另首次family00按独立回收记录处理。**运行偏离**：发现反复卡在`simulation_context.play`后，监控在>180秒加轮询延迟时提前取消该自有启动worker，而未一律等到登记的1800秒上限。模型/配置/源码、任务和每机会最多3次规则未变；不把提前回收伪称原登记截止。所有首错、栈、worker退出和回收理由公开。

56个合法自主回合均在首动作前读回真实插入件/孔XY及有符号位移[−93.4007259,+35.7254029]mm；最大物体/位移误差2.4002e−7m，孔XY误差2.3627e−7m，全部通过1e−5m阈值。29个软件完结配对的可观测位置、四元数、q/qdot、速度及执行器目标核验全部通过，最大绝对分量差7.1526e−7（各字段单位见JSON）。两策略在同一双lane物理波、交替lane顺序执行；不声称隐藏物理状态完全相同。冻结源码为`8dccb0d6429cd28d0fef3fa9008a8985c366978a`，293个Python源SHA于终测关闭后逐项保持；训练源SHA另核对。终测全程无专家权限/影子专家计算，V始终无动作后验、无教师未来力、无DP或DINO。

| 实测推理时序（单role单lane，毫秒） | V | B |
|---|---:|---:|
| 全控制调用，mean / p95 | 8.617 / 20.255 | 24.649 / 94.046 |
| 规划tick完整调用，mean / p95 | 20.956 / 22.734 | 103.638 / 101.470 |
| 全调用最大值（含冷启动） | 242.227 | 1087.821 |
| 规划/控制/物理频率 | 10/60/120Hz | 5/60/120Hz |

计时为同步的完整role控制调用，并加上分开计量的DINO调用，含预处理及CPU命令返回；不含物理/渲染、记录落盘和资源等待。规划tick行包含该tick全部控制工作，不能当成仅网络前向。V统计16,626个控制调用/2,790个查询tick，B为17,435/1,472；原始逐调用数值随例公开。V用三路RGB、29维关节、五指局部三轴力；B保留原G00前端的RGB-D/DINO/本体及其完整Transformer后端的接触/触觉与反馈历史，G00前端不启用独立G10触觉分支。两组均经同一原生投影/限位和队列。60Hz是仿真控制时钟，以上不是整机真实时间60Hz达标证明。

从清理前登记到最终科学owner退出共9.1433h，9个owner实际区间并集8.7804h（含准备、等待与失败，不是GPU小时）；后续CPU证据导出/发布不计入该结束点。原始64终测结果/轨迹本轮未读；历史已打开16仅引用原汇总（同池A/B各2/16、旧池等更新各3/16），没有与新32分子直接相减。单个训练种子、三家族技术缺失、同一整套策略同时改变多项组件，限制泛化和因果解释。

完整证据见[索引](evidence/vitacformer_migration_20261129_01/README.md)、[逐family结果](evidence/vitacformer_migration_20261129_01/final32/per_family.csv)、[合法配对与时延](evidence/vitacformer_migration_20261129_01/final32/analysis_supplement.json)、[训练曲线](evidence/vitacformer_migration_20261129_01/training/learning_curves.png)、[关闭回执](evidence/vitacformer_migration_20261129_01/closure.json)。

清理前基点为 `3e35af17f1c9dd418f3f4da829b44ac01fd444e3`，本地与目标远端头一致、工作树干净；实际 push URL 为 `https://github.com/mao455/bcrl_visualTactile.git`，仅允许目标 `feature/tight-state-foundation`，第二仓持续冻结。

实际删除 705 个路径：39 个代码/配置/专属测试，666 个旧记录及重复快照。代码包括16个旧报告/报告入口、3个已闭合专用study owner、14个单次retry/resume配置及6个专属测试。仍在主线消费的接管审计已提取到 `visuotactile.takeover_audit`；通用自主入口明确安装登记配对reset和禁用专家作用域。保留在用模型各版本、reset注册、原生评估、正式模型和唯一源轨迹。

按独立device/inode且仅完全unlink者计算，本轮释放 **4.509827 GiB**（4,842,389,504 bytes）；不将仍由best/milestone引用的硬链接重复计入。项目lstat清理前 398,956,666,880 bytes、清理后 394,170,798,080 bytes，后者为轻量交付文件写入前快照，差值含本轮新审计文件，故与unlink总量不同。历史清理不累计。本轮未移动旧目录到新archive。

原400份源HDF5均能打开且大小匹配。B/plus_corrected24 manifest SHA `ea94f44454601ab772901176e1ba9248ebafe00364de5a15bb197d453a6908aa`，262条源轨迹完整实际SHA全部匹配，合计81,848,798,445 bytes；256训练/6验证划分保留。冻结B前端 `1f5da2b8d6d6c97e8b0cd7ce758f0493e287f486e0021bf73dfefe7a2197b4d9`，后端 `5b2b919dcc9f8a3911fab3aed9173431c44a0b96b79b04c2fe2ea3a5e9cf44aa`，完整加载通过。

正常 `tools.tight_project evaluate` 对已打开的开发seed28851006执行完整A/B：A324 tick跌落、B423 tick跌落，均合法且软件完整；真实有符号100mm布局、可观测初态配对通过，专家网络未加载，owner/worker/monitor均回收。此为清理验收，不计新策略或新终测。58项接管/主入口检查及34项配对/禁用专家检查通过。

删除中断与110份旧非保护载荷SHA未持久化的限制见[证据索引](evidence/vitacformer_migration_20261129_01/README.md)；路径、inode和大小可追溯，不伪造缺失SHA。

已固定上游 [RoboVerseOrg/ViTacFormer@d947882](https://github.com/RoboVerseOrg/ViTacFormer/tree/d94788272b5f5e18a80bf62e3e5d51e7d2581d77)，清理独立提交后开始方法实现。

正式预算已在看开发表现前锁定：seed0，256条/56训练family/60928合法锚点，6条/6验证family/1843锚点；有效batch128、微批32，60次完整遍历/28560成功更新，其中45轮教师未来触觉、15轮预测未来触觉。主结果固定末轮；不据开发/终测更换模型。实测纯计算约5.80h，不含I/O、验证、落盘及等待。

真实样本32步调试拟合与三头梯度非零检查通过，调试权重弃用；真实完整示范、交权后及2动作槽短尾通过NativeLane/PoolDataset输入逐元素核验，RGB/本体/触觉最大差均0。未来标签扰动不改变无后验部署预测。40项相关聚焦检查通过。

已在任何新终测观测前登记291129000–291129031共32新family，1525份历史登记/data/manifest元数据无seed重叠；原64终测结果与轨迹未读。技术错误最多同机会3次尝试，完整物理结果不重跑或替换家族。

论文与公开实现口径：正式来源为 [RSS XXII p129](https://www.roboticsproceedings.org/rss22/p129.html)，作者固定提交与许可证见 `third_party/vitacformer/UPSTREAM.json`。论文四路画面（顶置双目180×320与两路腕部256×280）、双臂/双手/颈部和十指力/力矩，迁移为本机三路RGB统一180×320、单手五指局部三轴力、29维实关节命令。无补零伪造第二手、力矩或第四相机。历史6帧按10Hz、触觉历史/预测各18帧按30Hz、100槽命令以60Hz原生时钟监督；未来触觉窗含当前帧。所有29个关节均为本机活动轴，关节顺序与限位从源HDF5元数据核对。深度、旧DINO及物体/孔真值不进入新策略。

论文写Adam与末端位置/旋转辅助损失；固定公开代码实际使用AdamW以及动作L1+10KL+触觉L1，本轮遵循后者，不加入自己的姿态辅助项。公开book-flip示例2000总轮/前75绝对轮不当作插销原实验记录；本轮预登记60轮/45教师轮。共享ResNet-18通用ImageNet初始化，其余seed0新初始化。保持512隐藏、3200前馈、8头、4编码/7解码、100动作槽。禁用未使用注意力权重返回以允许PyTorch选择算子，不宣称与作者环境逐位相同。

训练/验证保持原池256/6轨迹与family划分，包含旧未位移示范的原布局标记；正确布局24条均在训练中，合法tick共7698。原始400仅保护核验，不整体并入训练。源专家命令与原池numeric.pt逐tick核对；学生前缀只提供真实因果观测，交权过渡与非专家tick不作动作监督。动作与未来力分别使用各自时间网格和专家连续区间mask。padding不参与L1，无效教师槽使用预测值。统计只从训练family的有效样本拟合；动作相对该次规划真实q_t，在线先逐块还原绝对目标再按绝对执行tick作作者反向指数时间聚合。

从干净检出复跑须先按原项目安装Isaac Lab/原生任务依赖，并恢复本机列明的受保护轨迹与冻结B完整前后端，不下载作者示范或任务权重。当前机器入口为`.venv_isaacsim/bin/python`，PyTorch2.7.0+cu128/torchvision0.22.0+cu128，其余依赖见`requirements-vitacformer.txt`。所有阶段采用新独立outputs run，不能覆盖本轮已消耗session。示例（`RUN`和`OWNER`均替换为新路径，有限小时数显式提供）：

```bash
.venv_isaacsim/bin/python -m pip install -r requirements-vitacformer.txt
.venv_isaacsim/bin/python -m tools.vitacformer session --root RUN --session-root RUN/prepare_owner01 --phase prepare --hours 4
.venv_isaacsim/bin/python -m tools.tight_project prepare --job RUN/prepare_owner01/job.json
.venv_isaacsim/bin/python -m tools.vitacformer register --root RUN --plan configs/vitacformer_evaluation.json
.venv_isaacsim/bin/python -m tools.vitacformer session --root RUN --session-root RUN/train_owner01 --phase train --hours 36
.venv_isaacsim/bin/python -m tools.tight_project train --job RUN/train_owner01/job.json
.venv_isaacsim/bin/python -m tools.vitacformer session --root RUN --session-root RUN/dev_owner01 --phase development --hours 4
.venv_isaacsim/bin/python -m tools.tight_project evaluate --job RUN/dev_owner01/job.json
.venv_isaacsim/bin/python -m tools.vitacformer session --root RUN --session-root RUN/test_owner01 --phase test --hours 12
.venv_isaacsim/bin/python -m tools.tight_project evaluate --job RUN/test_owner01/job.json
.venv_isaacsim/bin/python -m tools.vitacformer report --root RUN
```

恢复只在确实技术中断且完整恢复态可用时，用新owner、原截止内的有限session并对`session --phase train`增加`--resume`；模型、AdamW、更新计数与调度公式、epoch打乱/游标、CPU/CUDA/NumPy/Python RNG、逐锚点覆盖与部分轮统计一起恢复，未落盘尾更新单列弃用。正式完成后禁止重启本轮训练。

原专家正控：CPU物理首次145tick严格成功；正式CUDA物理139tick严格成功，两个原生子目标、实际100mm布局读回均通过。CUDA前两次尝试分别在首动作前遇到辅助场景查询self-hit错误、CPU专家与CUDA观测的设备拼接错误，均保留原错和精确身份回收记录。实时网格碰撞准入、物理、reset及成功判据未改；辅助查询失败仅记诊断，专家观测显式转到其既有CPU设备。42项相关检查通过。

正式训练终态：60次完整合法锚点遍历，28,560次成功optimizer更新，无技术中断或恢复；60,928个训练锚点各访问60次，共3,655,680次。每轮476更新，有效batch128、microbatch32，末批按实际样本数处理。45轮教师阶段在update21,420结束，随后15轮预测阶段完成。实际训练墙钟22,283.26秒（6.190小时），含验证与落盘，不是纯GPU小时。1843个验证锚点每轮完整走无后验z0和预测未来触觉。

| 完整轮次 | 成功更新 | 验证动作L1 | 验证触觉L1 |
|---|---:|---:|---:|
| 1 | 476 | 0.306248641 | 0.303625694 |
| 45 | 21420 | 0.212813887 | 0.204648984 |
| 60 | 28560 | 0.212150874 | 0.205987191 |

以上均为归一化、padding置零后的公开实现均值；训练后验损失与部署先验验证不等价。最终权重固定`training/epoch60.pt`，SHA-256 `841a3e8d931d65fc8bee287364dcba9398f934dba2143652bdf283b4bdf99f98`；归一化SHA `46073ef3719feacbdf7f0146b1f5a6340a55b895556e1759a75932b03551b7fa`。完整恢复态`training/resume.pt`和课程切换`training/epoch45.pt`留原机。

训练完成后另行实际删除本轮生成的262份`rgb180x320/*.npy`缩放缓存，全部预先记录SHA、device/inode与分配块，释放46,461,194,240bytes（43.270359GiB）。该项与开工时705个历史退役路径/4.509827GiB分开计数；本轮合计967个路径、47.780186GiB，不累计以往清理。缓存可由保留的262份原始RGB源重建；实际路径全部消失，原始数据、统计、正式模型与恢复态保留。

实际运行根为`outputs/visuotactile/run/vitacformer_migration_20261129_01`。所有大载荷定位与完整SHA见`reproduction_assets.json`；登记B池manifest的逐字节副本为证据目录`pool_data.json`，复跑前恢复到配置所列`.../plus_corrected24/B/state_data/data.json`，同目录`numeric.pt`也必须按资产清单恢复。262份原始传感轨迹的路径/SHA见`pool_source_sha.csv`；二次全量SHA核对见`post_cleanup_raw_sha_audit.json`。公开仓库没有大权重、恢复态或原始RGB-D。上面命令只说明另建有限session的复跑方法，不授权重启本轮；新32已打开，重放只能称复查，不能再次称全新盲测。新的科学比较必须另行授权并重新登记无重叠家族。
