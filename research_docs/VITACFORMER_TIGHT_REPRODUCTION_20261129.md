# ViTacFormer 在 Tight-Insertion 上的公开实现迁移复现

清理与真实主线验收已完成并单独提交 `8a286d26`。ViTacFormer 正式训练正在执行；新32家族配对终测尚未打开，尚无新策略正式闭环成绩或晋升。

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
python -m pip install -r requirements-vitacformer.txt
python -m tools.vitacformer session --root RUN --session-root RUN/prepare_owner01 --phase prepare --hours 4
python -m tools.tight_project prepare --job RUN/prepare_owner01/job.json
python -m tools.vitacformer register --root RUN --plan configs/vitacformer_evaluation.json
python -m tools.vitacformer session --root RUN --session-root RUN/train_owner01 --phase train --hours 36
python -m tools.tight_project train --job RUN/train_owner01/job.json
python -m tools.vitacformer session --root RUN --session-root RUN/dev_owner01 --phase development --hours 4
python -m tools.tight_project evaluate --job RUN/dev_owner01/job.json
python -m tools.vitacformer session --root RUN --session-root RUN/test_owner01 --phase test --hours 12
python -m tools.tight_project evaluate --job RUN/test_owner01/job.json
python -m tools.vitacformer report --root RUN
```

恢复只在确实技术中断且完整恢复态可用时，用新owner、原截止内的有限session并对`session --phase train`增加`--resume`；模型、AdamW、更新计数与调度公式、epoch打乱/游标、CPU/CUDA/NumPy/Python RNG、逐锚点覆盖与部分轮统计一起恢复，未落盘尾更新单列弃用。正式完成后禁止重启本轮训练。

原专家正控：CPU物理首次145tick严格成功；正式CUDA物理139tick严格成功，两个原生子目标、实际100mm布局读回均通过。CUDA前两次尝试分别在首动作前遇到辅助场景查询self-hit错误、CPU专家与CUDA观测的设备拼接错误，均保留原错和精确身份回收记录。实时网格碰撞准入、物理、reset及成功判据未改；辅助查询失败仅记诊断，专家观测显式转到其既有CPU设备。42项相关检查通过。
