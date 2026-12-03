# Tight-Insertion C：编码器架构迁移，未加载作者点云预训练权重

本文件登记方法与运行入口；正式结果将写入独立中文结果报告。只训练 C。历史 B 为只读参照，A/B/V 不在本任务运行范围。

固定作者仓库 [LFGfg/TransDex@a4151879701bfb85a45447fa6d99fea07dd8c7dc](https://github.com/LFGfg/TransDex/tree/a4151879701bfb85a45447fa6d99fea07dd8c7dc)，论文 [TransDex v2](https://arxiv.org/abs/2603.13869v2)。作者类从只读检出按 SHA 校验、AST 提取执行。只修复 FusionNetwork.py 一处缩进语法错误；本机没有 pointops CUDA 扩展，FPS/KNN/index 改用 Torch 同类操作，FPS 起点固定索引0。全场彩色点云与可观测掌坐标裁剪分别取1000点，外层按有效像素序号等间隔选取；局部作者 Group 内再做64中心 FPS、32邻点 KNN。

C 前端保留原 B 的 H24、commit12、29维关节命令扩散规划，替换为作者局部 MaskPointTransformer 与全局 PointEncoderXYZRGB 的512维视觉读出。视觉和机器人历史不接触力或指尖测量位置。后端保留60Hz原 Transformer、计划与执行反馈路径；以每指真实三轴合力、指身份、FK指尖区域位置和有效位构成共享力投影，保留两次120Hz物理采样。作者 MiniPointNet、六轮 self-attention / 力 query cross-attention 形成64维反馈。该位置是指尖测量区域近似，不是密集阵列接触点。无新增姿态辅助头、真值裁剪、未来触觉、专家接管或执行器。

数据池 SHA `ea94f44454601ab772901176e1ba9248ebafe00364de5a15bb197d453a6908aa`，256训练/6验证，切分、真实旧布局标记与合法专家动作 mask 沿用 plus_corrected24/B。形状与语义兼容的非编码器参数从该轮真实起训 B 父本复制；新编码器固定种子初始化。前端60轮/12360更新、后端60轮/48720更新，固定末轮。前端结束后只以 C 自己的末轮 EMA 重建 nominal 与冻结点特征，后端力融合层持续参与动作损失。继承 B 原有动作目标的掌 FK 项，不新增掌内姿态监督。

```bash
git clone https://github.com/LFGfg/TransDex.git outputs/third_party/TransDex-a4151879
git -C outputs/third_party/TransDex-a4151879 checkout --detach a4151879701bfb85a45447fa6d99fea07dd8c7dc
.venv_isaacsim/bin/python -m pip install --no-deps timm==0.9.12
.venv_isaacsim/bin/python -m tools.transdex_c points --root outputs/visuotactile/run/transdex_C_20261201_01
.venv_isaacsim/bin/python -m tools.transdex_c_acceptance frontend
.venv_isaacsim/bin/python -m tools.transdex_c_acceptance transport
.venv_isaacsim/bin/python -m tools.tight_project train --job outputs/visuotactile/run/transdex_C_20261201_01/training_job.json
```

正式训练和评估需要本机原始源轨迹、父本、归一化和有限 session；调试更新和其载荷均为 disposable，不能部署为正式模型。门检包含原始 RGB-D 投影、实际 C 批量控制器与离线同历史最终命令误差、reset 清空、原 B 两完整轨迹目标更新，以及真实 C 空间特征下的后端梯度和力响应。它们不代表闭环能力。
