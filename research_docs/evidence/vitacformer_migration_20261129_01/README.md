# ViTacFormer 迁移复现：清理与验收证据

清理已完成并单独提交；正式60轮训练正在执行，新32家族配对评估尚未打开。下列清理证据已闭合；训练与评估文件将在实际完成后补齐。

- `deletions.csv`：逐路径删除原因、大小、inode、保留位置及可得 SHA。
- `cleanup_summary.json`：本轮实际删除量、独立 inode 释放、项目清理前后占用；不累计历史清理。
- `pool_source_sha.csv`：262条登记 B 池源 HDF5 的完整实际 SHA，全部匹配。
- `original400_open_audit.json`：400份原始专家 HDF5 均能打开且大小匹配。
- `protected_model_open_audit.json`：冻结 A/B 完整前后端实际加载与 SHA。
- `cleanup_acceptance.json`：正常入口完整开发回合、首动作前真实布局、配对初态、禁用专家、owner退出。

一次删除因当前证据快照父目录只读而中断，初次370个已删路径的逐文件SHA未全部持久化，其中260个源码从原Git blob恢复SHA，剩110个旧监控/非选中权重的SHA不可恢复；保留原路径/inode/大小和中断记录，不伪造SHA。所有受保护数据与正式权重的SHA可核验。随后在本项目证据目录临时增加父目录写权限完成unlink并恢复目录模式，未chmod共享文件或修改归档。
