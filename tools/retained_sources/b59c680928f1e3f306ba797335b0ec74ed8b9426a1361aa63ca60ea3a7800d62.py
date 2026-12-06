from pathlib import Path
import json
R=Path.cwd(); P=R/'research_docs/evidence/project_unification_20261118'
lead='''## 2026-11-18 工程统一：唯一当前入口为原 bc+rl_RSS

当前权威代码目录 `/home/CNS2025331827/docs/bc+rl_RSS`，分支 `feature/tight-state-foundation`。
已从最新研究主线451f591接续，不能再从continuous_vision或其他平行目录开发。
**新实验只增加配置和outputs中的独立run，不在docs下复制完整项目或创建平行工作树。**
130旧工作树已通过Git move移入 `outputs/project_archive/20261118/worktrees`，锁定并保留旧路径兼容软链接。
归档内受跟踪文件为只读，其中内容相同的大文件共享硬链接；不得原地chmod/编辑归档文件。
独有提交、脏内容、未知文件和失败证据保留；需要取用时复制到当前工作区并审阅，不能批量合并旧方法。

统一入口 `python -m tools.tight_project {status,prepare,train,dagger,evaluate}`，执行必须提供显式job及有效有限session。
本轮0训练更新、0DAgger；原400/当前130数据、72阶段完整A/B和候选均保护。两次61tick真实Kit验收不是成功率评估。
完整目录清单、恢复检查、推理一致性、未解决的历史缺失链接及命令见
[工程统一报告](research_docs/PROJECT_UNIFICATION_20261118.md)。以下均为历史阶段，不授权自动重启。

'''
for name in ['AGENTS.md','research_docs/SESSION_HANDOFF.md','research_docs/USER_RESEARCH_DIRECTION.md','research_docs/README.md']:
 p=R/name;text=lead if name=='AGENTS.md' else lead.replace('(research_docs/PROJECT_UNIFICATION_20261118.md)','(PROJECT_UNIFICATION_20261118.md)')
 p.write_text(text+p.read_text())
change='''## 2026-11-18 工程统一与断点恢复修复

- 唯一当前工作区回到原bc+rl_RSS，旧3e11d62及本地文档分别保存在私有归档分支，再通过Git快进接到451f591；未覆盖脏研究成果。
- 131路径逐项盘点，130 Git worktree move/lock归档，旧路径兼容；只对归档内SHA256一致的受跟踪大文件做只读硬链接去重。没有删除模型、数据、未知文件或失败证据。
- 新 `tools/tight_project.py` / `configs/tight_project.json`：显式配置队列、单owner锁、监控与截止/STOP约束；训练/采集/评估不再需要复制日期owner。旧脚本作为历史复现保留。
- 抽出 `visuotactile/paired_execution.py` 与 `tools/tight_evaluate.py`，旧paired_eval/video_eval转发。已对照配对函数AST；保留原生reset RNG、可观测状态检查与视频钩子行为，不改变控制数学。
- 修复 `anchor_continue.restore_residual_training` 对重复访问deck的错误长度校验：调用已验证逐轨迹次数，对Counter逐项检查，保留断点顺序、cursor、optimizer及RNG。未增加训练更新。
- 106项聚焦检查通过；原400及当前136(train130/val6)HDF5校验，16保护文件SHA不变，八份真实DP/Transformer恢复状态通过。迁移前后A/B同真实记录25tick×2lane输出最大差0。
- 新统一入口已运行一次两lane Kit验收：A/B各61控制tick，三相机/完整模型/控制/退出通过；截断不计成功率。全目录链接不存在新断裂，迁移前18494历史失效链接保留并明确不宣称修复。
- 完整路径、磁盘计量、独有代码处置及验收范围见 `PROJECT_UNIFICATION_20261118.md` 和 `evidence/project_unification_20261118/`；完整原始清单/迁移日志在本机归档audit。

'''
p=R/'research_docs/CHANGELOG.md';p.write_text(change+p.read_text())
p=R/'research_docs/CONTRACTS.md';p.write_text('''## 2026-11-18 工程入口合同

当前代码唯一入口为bc+rl_RSS；`tools.tight_project`接收tight_project_job_v1的显式operation/stages/resource_root。
不从旧日期owner推断预算或自动复活历史run。stage参数以literal argv传递，禁止任意模块与跨operation隐式工作。
registry只登记路径/模型阶段/接口；真实模型和数据仍以现有配置、manifest、SHA为准，不静默重写历史绝对路径。
A实际到达构型与几何项、B专家命令、完整DP+Transformer、真实视觉触觉历史、mask/交接、120/60/5Hz和29维最终目标均保持。
后端恢复的重复采样deck按已验证episode multiplicities核对，保存的顺序/cursor不能重抽；普通与stratified旧合同仍保持。
源身份冻结检查不绕过：真实CPU状态恢复已验证，不等于授权原地重启已截止历史session或宣称GPU后续优化逐位相同。

'''+p.read_text())
# Keep the full private dirty-document diff locally, publish a compact migration receipt.
events=json.loads((P/'main_migration.json').read_text());out=[]
for e in events:
 if e['args'][0]=='diff':out.append(dict(cwd=e['cwd'],args=e['args'],full_patch='outputs/project_archive/20261118/audit/main_migration.json',patch_bytes=len(e['stdout'].encode())))
 else:out.append(e)
(P/'main_migration.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
