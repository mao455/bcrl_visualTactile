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
