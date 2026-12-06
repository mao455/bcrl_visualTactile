from pathlib import Path
import json,csv,shutil,hashlib,time
import numpy as np
from visuotactile.vitac_data import read_json
from visuotactile.training_resources import atomic_json
r=Path(__file__).resolve().parent;project=Path.cwd();e=project/'research_docs/evidence'/r.name
assert read_json(r/'postcleanup_reload.json')['passed']
cl=read_json(r/'cleanup_complete.json');close=read_json(r/'closure_audit.json');sm=read_json(r/'final32/summary.json');main=read_json(r/'main_comparison.json');offline=read_json(r/'offline/new_first/summary.json')
for name in ['postphysics_numeric_audit.py','closure_summary.py','postcleanup_reload.py','write_final_report.py','cleanup_ready.py','audit_and_export.py','postcleanup_reload.log','postcleanup_reload.json','closure_audit.json','cleanup_before.json','cleanup_complete.json','cleanup_retained_unique_numeric.json','cache_rebuild_contract.json','command_chain_by_case.csv','paired_closed_loop_divergences.csv','failure_stage_census.json','pooled_execution_timing.json','execution_clock_and_command_audit.json','execution_clock_and_command_audit.csv']:
 shutil.copy2(r/name,e/name)
for stage in ['aggregation_development','final32']:
 for name in ['per_family.csv','summary.json']:shutil.copy2(r/stage/name,e/stage/name)
for name in ['pipeline_owner.json','pipeline_exit.json','pipeline_complete.json','timing_instrumentation_amendment.json']:shutil.copy2(r/name,e/name)
for owner in (r/'owners').iterdir():
 if owner.is_dir():
  for p in owner.glob('*.json'):
   d=e/'owners'/owner.name/p.name;d.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,d)
text=f'''# ViTacFormer＋本任务逐拍执行适配

本轮已经完成从头训练、96个正式自主机会、独立重载、旧V实删和轻量证据导出。同一份新权重，逐拍执行严格成功 **5/32**，作者聚合 **0/32**，冻结B **6/32**。抓持、搬运及严格插入均出现观测改善；尚无优于B的证据，保留正式A/B，不晋升或依据已打开终测追加训练。

实际root：`outputs/visuotactile/run/vitacformer_execution_20261130_01`。从`a26c50c55bc55f1b57b76f60d44f118200869d7a`接续，核心适配提交`a2b8a17e3aa423554dd531c7fc362704e8e2af2b`。作者固定`RoboVerseOrg/ViTacFormer@d94788272b5f5e18a80bf62e3e5d51e7d2581d77`只读；目标仅`mao455/bcrl_visualTactile`既有`feature/tight-state-foundation`，第二仓零访问/零写入。完整证据入口：[README](evidence/{r.name}/README.md)，[96例表](evidence/{r.name}/final32/per_family.csv)。

## 正式结果与区间

新family `291131000–291131031`在训练和看新结果前登记排重。两V读取完全相同的seed1末轮权重及统计，唯一部署差别为作者聚合10 Hz与最新块第0槽60 Hz。B保持5 Hz DP＋60 Hz Transformer完整策略。物理、增益、位置投影、原生队列、120 Hz物理/60 Hz控制及评分均沿用。

| 策略 | 已证实严格成功/32 | 合法完结 | timeout | fall | 碰撞拒绝 | 技术未知 |
|---|---:|---:|---:|---:|---:|---:|
| V作者聚合10 Hz | 0/32 | 31 | 31 | 0 | 0 | 1 |
| V最新块60 Hz | 5/32 | 31 | 26 | 0 | 0 | 1 |
| 冻结B | 6/32 | 32 | 24 | 2 | 0 | 0 |

两个未知均为family001的两V，各3次启动耗尽。未知保留32分母，不能称物理失败。96机会全部耗尽，无补跑物理失败、替换family或新训练。末轮固定，终测没有用于选模。成功V的family后缀005/014/025/027/028，完成transition数375/370/325/675/354；原生各阶段计时规则未修改，因此不能把601误称所有回合全局上限。B成功003/004/008/011/016/022，与V成功集合不重叠。

| 合法配对差（左−右） | n | 胜/负/同成/同败 | 差pp | 配对bootstrap95% pp | 保守精确95% pp |
|---|---:|---|---:|---|---|
| 最新60−作者10（主比较） | 31 | 5/0/0/26 | +16.1290 | [3.2258,29.0323] | [−8.6151,36.2493] |
| 最新60−B | 31 | 5/6/0/20 | −3.2258 | [−22.5806,16.1290] | [−35.4537,29.8639] |
| 作者10−B | 31 | 0/6/0/25 | −19.3548 | [−35.4839,−6.4516] | [−40.0206,6.7966] |

全32已证实成功比例的主差为+15.625pp、最新60−B为−3.125pp，与31合法配对估计分开。bootstrap为200000次family配对重采样、seed20261129；保守界为同时精确二项discordance概率相减。主比较只有5个discordant，双侧精确McNemar p=.0625；小样本的bootstrap正区间不足以排除不确定性，不能宣称已可靠超越作者聚合或B。

## 最早差距与剩余失败

| 策略 | 持稳12拍 | 持稳且原生stage0最大关键点≤60mm | 原生15mm门 | 累计10次首子目标 | 严格插入 |
|---|---:|---:|---:|---:|---:|
| 作者10 | 11 | 5 | 0 | 0 | 0 |
| 最新60 | 28 | 25 | 12 | 9 | 5 |
| B | 26 | 21 | 15 | 10 | 6 |

持稳诊断要求两个物理子步均至少两指力>0.1N、物体高于本回合tick24–47的z中位数20mm，连续12控制拍，最早tick47。60mm使用原生stage0关键点**最大**距离，不是物体中心距离；首子目标为原生累计10次，非连续10次。15mm门单列，五项不可未经检查当作严格嵌套漏斗。

差距最早出现在抓持：作者10的31合法回合中20个没有持稳，最新60为3个。作者另6个持稳未到60mm、5个近孔未进15mm。最新60仍有3个持稳未近孔、13个近孔未进15mm、3个进15mm未完成首子目标、4个过首子目标仍未严格成功。相对B，最新60持稳28>26、近孔25>21，但15mm为12<15、严格成功5<6；剩余主要损失在近孔后的精细对准与后续插入，且仍有早期失败。逐例阶段和命令链见CSV，不能从总数推断某个网络层单独致因。

31个两V合法配对在第0个控制transition就出现选中目标、投影后命令及实际目标差异。例family000，原始选中目标最大差0.949976rad、投影后0.0516194rad；实测q在该transition后最大差0.00812833rad。扣除各lane基座平移后，物体位置差首次>1mm发生在tick51–67，逐例可查。这是独立闭环分叉描述，不是同一真实历史上的专家误差。离线同块试验另证明作者冷启动补块会从首拍改变命令。

请求→实际应用→两物理子步执行器目标的核验最大差均0。**这不等于机械跟踪精确**：按回合等权，作者10/最新60/B的实测q−实际目标臂MAE为0.001669/0.002853/0.004500rad，手MAE为0.017269/0.038021/0.039157rad。三策略各自产生不同轨迹，不能直接当跟踪能力的受控优劣。各回合完整臂/手MAE/P95/最大值和投影偏移在`command_chain_by_case.csv`。

## 四配置开发与同历史离线诊断

四配置复用同一V前向、传感器与原生循环：作者聚合10 Hz包含首块复制；真实历史10 Hz仅用真正覆盖目标时刻的块、同指数权重重归一化；最新10 Hz逐槽0–5；最新60 Hz每控制拍完整重算V并取新块第0槽。每块相对预测仅反归一化一次，加生成时实测q得到绝对rad，再以**上一实际执行器目标**作原生可达投影。跨reset清空且lane状态独立。

恒定/斜坡/保存真实预测块验收及11项聚焦检查通过。真实历史首拍等于首块0槽；第96拍已有17个真实块，作者/真实历史相同有效槽差为0（门槛1e−6rad）。旧真实块冷启动差最大0.9155305rad。最新10/60首拍同输入0槽一致。

原在线专家在28851006正控139拍严格成功。旧首层/末层两家族12个自主开发机会均合法完成：

| 旧权重与配置 | 成功/2 | 持稳/2 | 持稳且60mm/2 | 15mm/2 |
|---|---:|---:|---:|---:|
| 首层作者10 | 0 | 0 | 0 | 0 |
| 首层真实历史10 | 0 | 2 | 2 | 0 |
| 首层最新10 | 1 | 2 | 1 | 1 |
| 首层最新60 | 1 | 2 | 1 | 1 |
| 末层作者10 | 0 | 2 | 0 | 0 |
| 末层真实历史10 | 0 | 1 | 0 | 0 |

首层最新两臂都只在28851000成功，分别255/294拍；28851006均失败。真实历史000在341拍跌落。这只能说明两个已打开开发初态：去除补块改善该首层抓持；在该开发相邻对照中去除跨块平均增加一次严格成功；最新10与60均1/2，不能据此证明提高频率单独有益。正式主比较**同时改变聚合与查询频率**，不是单因素因果实验。V对B只支持传感器与结构都不同的整套策略比较。

24条正确布局专家（7698合法tick）与6验证（1843锚点）分列，对每个合法锚点使用真实因果历史。理想专家未来命令组成块时，训练24首拍作者聚合相对当前专家命令的臂/手MAE为0.0401160/0.1983136rad，前0–96拍为0.0123156/0.0781567；真实历史及理想第0槽误差0。即使预测理想，首块复制聚合仍有启动偏移。

新seed1模型的训练24全合法锚点第0槽臂/手MAE为0.00146649/0.01648696rad，验证6为0.00151214/0.01728203rad。新模型首拍在训练24上第0槽0.00114278/0.01816367，作者聚合变为0.04123375/0.20746176rad；验证6首拍分别0.00114435/0.01836455与0.04186105/0.20568717。整体分位数、少量逐层代表行、理想/模型/聚合/投影与原专家实际跟踪单列在`offline/{{old_first,new_first}}/`。这些离线q属于生成记录的专家，不是V闭环跟踪；离线投影也只用原专家执行器参考，不伪装为V真实执行。

## 正式训练与可独立重载资产

固定原池清单SHA `ea94f44454601ab772901176e1ba9248ebafe00364de5a15bb197d453a6908aa`，262唯一源全SHA前后通过；256训练/6验证、每遍60928/1843合法锚点，24正确示范已经在池内，未重复加入或加权，新采集0。

作者公开首层ACTPolicy/DETRVAE、4编码层/7解码层/8头/宽512/FF3200、原mask与可训练集合、三RGB共享ImageNet ResNet18、双向跨模态与未来触觉条件100槽动作解码保持。实际新seed1初始化独立重建一致，非骨干参数与seed0不同、ImageNet骨干相同。初态SHA `ba4003cae962266384ca5c3c4c727b053afb2ff9442bf04401f50b021795b7f1`。输入为真实三RGB、6×29本体10Hz、18×30局部力30Hz，指序食/中/环/拇/小；历史时钟分别记录。100槽均监督`u_expert[t+k]−q_t`，学生前缀仅历史，过渡及尾槽按原动作/触觉mask处理。

实际完成60完整遍历、28560有效AdamW更新，每锚点恰60访问；45教师/21420步、15预测/7140步。有效batch128；主/骨干LR1e−4/1e−5、weight decay1e−4、1000warmup后作者余弦；预测阶段LR步和占2.6706694%。损失动作L1＋10KL＋未来触觉L1，100槽监督保持，训练未中断，无弃用尾步。实际训练墙钟7.35113h；固定epoch60，没有验证选模或终测后补训练。

验证第0槽/全块有效槽MAE由epoch1的0.0402118/0.1052324rad降至epoch60的0.0134755/0.0766318rad。末轮训练动作/触觉/KL分别0.0775047/0.1253302/2.74349e−6，验证动作/触觉0.2225923/0.2083606；这些归一化损失与rad误差分列。完整逐更新回执、60928行覆盖表、动作/触觉/KL及验证曲线均公开。

当前部署件（大载荷留原机）：

- 末轮：`{r}/candidate/training/epoch60.pt`，SHA **`30d884af770c65d13c730994545c4d8d14cbcd1f5912b3498b23bd3294b0bd23`**。
- 完整恢复：`{r}/candidate/training/resume.pt`；配置`candidate/locked_config.json`；归一化`data/normalization.json`，SHA `46073ef3719feacbdf7f0146b1f5a6340a55b895556e1759a75932b03551b7fa`。训练/清理后均独立进程实际重载。
- 冻结B前端SHA `1f5da2b8d6d6c97e8b0cd7ce758f0493e287f486e0021bf73dfefe7a2197b4d9`、后端SHA `5b2b919dcc9f8a3911fab3aed9173431c44a0b96b79b04c2fe2ea3a5e9cf44aa`；完整绝对路径/配置在`final32/freeze.json`。清理后完整DP/Transformer控制器及统计实际重载。

## 时钟、实测耗时与公平性审计

正式作者臂18631控制transition、3131次真实前向；最新臂19124transition、19124次真实完整前向，逐例查询槽、保存预测块与命令选择自重放误差<1e−6rad。每个查询仅消费已到达三相机、本体与触觉时间戳；anchor q等于该拍实测q。未来实测触觉与动作后验仅训练使用；部署预测触觉、z=0，无DINO/DP/B后端/专家/物体孔位真值作为V输入。

| 正式V逐拍实测，ms | 作者10 P50/P95 | 最新60 P50/P95 |
|---|---|---|
| 同步V前向 | 13.305/16.180 | 13.025/15.576 |
| 角色控制调用（含输入处理） | 9.185/25.157 | 22.974/29.939 |
| 共享控制调用至两物理子步完成 | 94.859/136.287 | 102.695/148.414 |

角色控制所有拍汇总，因此作者非查询拍降低中位数。端到端包含同时活跃另一策略，不能当V单独部署延迟；episode wall另含记录等工作。最新V虽然仿真每拍都查询，角色控制P50已>16.667ms，本机这组运行未达到墙钟60Hz。旧006最新60为10.0167仿真秒/72.724墙钟秒，也不是实时。

时序仪器在旧开发中补齐，8/12旧开发缺端到端逐拍分位数（28851006六臂＋28851000作者/真实历史首层），保留其前向/控制调用/episode wall；剩余4开发与全部62正式V合法回合有端到端计时。未重跑缺失例，明确更正最初“四例缺失”的计数。修改只加计时，训练及新32前源码已冻结。

94合法回合实际100mm有符号位移与固定孔位核验通过；93可用策略对初态检查均通过（31family×3对），family001缺两V，不能伪称96对有初态证据。可观测检查覆盖基座相对物体/孔、q/qdot、速度和初始执行器目标，未宣称隐藏物理状态逐位一致。模型及worker冻结源码SHA保持，禁止专家/后验/未来输入记录通过。

## 旧V实删与可恢复边界

已授权清理在全部开发、训练、正式机会与导出完成后执行。逐文件删除前SHA、源清单、inode/nlink和实际分配块见`cleanup_before.json`、`cleanup_complete.json`。活跃fd/mmap消费者为0；278个独立inode均单链接，实际unlink278路径：

| 删除类别 | 路径数 | 分配块GiB |
|---|---:|---:|
| 旧V参数及恢复/暂停副本 | 13 | {7804080128/2**30:.9f} |
| 旧预处理records副本 | 3 | {157138944/2**30:.9f} |
| 旧可重建RGB缓存 | 262 | {46461190144/2**30:.9f} |
| 本轮合计 | 278 | **{cl['released_gib']:.9f}** |

删除包含migration的epoch45/60/resume、readout首层/末层epoch45/60/resume、旧initial及暂停目录内独立副本；不是只删十个canonical路径。旧缓存被新data引用的软链已解除，改为新root自己的可重建缓存路径，重建命令见证据。在线模型无需训练RGB。未移动或压缩重量文件冒充释放；不累计历史删除。文件系统空闲从{cl['disk_before']['free']}变为{cl['disk_after']['free']}字节，差{cl['free_delta_bytes']}，与独立块{cl['allocated_bytes_released']}的细小差异来自同期文件写入。

保留原400、262唯一源及观测/特征/合法纠偏、正式全部A/B、新V末轮与恢复及统计。旧唯一evaluation numeric.h5/trace/plans、小RNG状态、配置/曲线/结果/失败启动日志保留；没有发现可删冗余视频/临时包/core，不把唯一历史观测当重复导出删除。旧权重**已删除，SHA不是备份**，旧科学成绩仍可从轻量数值复核，但不能再凭旧SHA加载原权重。旧报告已添加退役说明。重量路径在outputs未受Git跟踪，本轮退役整份跟踪文件0；公开当前树无这些重量路径。

清理后独立CPU进程从新路径构建V及完整B控制器、检查统计/contract、读取262池索引并再次验证全部262源SHA，`postcleanup_reload.json`通过。没有启动新的物理机会。

## 进程闭合与历史边界

三个有限科学owner、所有91worker尝试（7专家/开发＋84正式）及monitor均有退出回执、children回收。共70正常退出、21登记300秒启动超时；正式84批中63正常/21超时。96机会的实际尝试次数为一次74、两次11、三次11，各不超过3；family层最多6批不等于单策略6次。底层原生play启动挂起原因未判定，失败保留。正式窗口18h界内完成，未改变截止与规则。

科学墙钟{close['scientific_wall_h']:.6f}h，三个正式owner区间并集{close['formal_owner_union_h']:.6f}h，含等待和失败，**不是GPU小时**。最初可选导入失败在科学动作前，分支恢复与审计/清理/发布不计入科学墙钟。目标分支的旧ref恢复及与a26c精确树核对见`branch_checkout_repair.json`，不计科学实删释放。

上轮首层/末层/B各0/32、0/32、4/32以及11/10/25持稳、1/1/17近孔仅历史背景，不混进本轮分母。原封存64未读，上一轮已打开新32不重启，本轮291131000–031也已耗尽。没有晋升、再选模或下一轮训练授权。
'''
(project/'research_docs/VITACFORMER_EXECUTION_20261130.md').write_text(text)
(e/'README.md').write_text(f'''# ViTacFormer＋本任务逐拍执行适配：已闭合轻量证据

[中文报告](../../VITACFORMER_EXECUTION_20261130.md)。同一seed1末轮权重：最新60为5/32、作者10为0/32，冻结B6/32；两V各1启动技术未知保留分母。训练60/28560，旧参数/派生数据实删278路径、50.684818268GiB。

- `final32/per_family.csv`及`summary.json`：全部96唯一机会、五阶段、严格结局及合法配对区间。每批包含所有成功/启动失败/未知的JSON与压缩日志。
- `main_comparison.json`、`failure_stage_census.json`、`paired_closed_loop_divergences.csv`：主比较方向为latest60−author10；独立闭环分叉按基座平移校正。
- `execution_clock_and_command_audit.*`、`pooled_execution_timing.json`、`command_chain_by_case.csv`与各例`execution_steps.npz`/`sensor_query_timestamps.json`：实际前向次数、因果时钟、选槽重放、投影/实际目标/实测q，均rad/秒。
- `offline/old_first`与`offline/new_first`：24训练/6验证分列、真实专家未来块、逐层代表行与可重算数值；专家记录q不能称V反馈。
- `candidate/training`：逐更新压缩回执、60轮动作/触觉/KL与验证误差曲线、60928锚点覆盖表、末轮SHA。大权重和唯一原始HDF5/RGB留原机。
- `cleanup_before.json`/`cleanup_complete.json`：实际删除前SHA/inode/nlink/blocks及逐路径终态。旧V权重已删除；SHA不是备份。唯一历史结果仍保留，旧模型不可再加载。
- `postcleanup_reload.json`、`closure_audit.json`及`owners/`：清理后新V/完整B/262池与源SHA重载，以及全部worker/owner/monitor退出回执。

无图像、大权重、完整HDF5或完整plans。原机完整载荷绝对路径见报告/源清单；只读离线重算：

```bash
.venv_isaacsim/bin/python research_docs/evidence/{r.name}/verify_lightweight.py
```

校验器核对SHA256SUMS、每例几何阶段、可观测初态、全部区间及主比较。不会训练或启动仿真；已耗尽机会不可重启。研究命令、缓存重建与删除后的复现限制见[REPRODUCE](REPRODUCE.md)。
''')
(e/'REPRODUCE.md').write_text(f'''# 复核与保留资产

权威项目`{project}`；本轮root`{r}`。适配源码提交a2b8a17e，作者d947882只读。环境`.venv_isaacsim`，`PYTHONPATH=.:rl_games`。

已执行的有限job入口为：

```bash
PYTHONPATH=.:rl_games .venv_isaacsim/bin/python -m tools.tight_project train --job {r}/owners/train_seed1_01/job.json
PYTHONPATH=.:rl_games .venv_isaacsim/bin/python -m tools.tight_project evaluate --job {r}/owners/final32_01/job.json
```

这些是历史复现命令，不可在已耗尽session原地重启。新科学运行需独立root、有限session和未使用family以及新授权；本轮不追加。

无需大载荷的复核：`verify_lightweight.py`。原机只读的结果重算脚本为本目录`postphysics_numeric_audit.py`及报告方法；脚本原始运行位置在root，依赖外部原始HDF5及plans，不能直接在证据目录启动。`audit_and_export.py`还需要保留的新权重/恢复和数据records。

旧V参数已真实删除，旧模型的SHA不提供参数恢复。开发结果、原预测块数值与旧层级误差仍可核对。原机262唯一源/新records/新统计可重建已删RGB：

```bash
PYTHONPATH=.:rl_games .venv_isaacsim/bin/python -m tools.vitac_execution_study rebuild-cache --root {r}
```

缓存重建会写约43GiB派生数据，本次只提供命令，未重建。在线推理不需要它。新epoch60与必要resume、固定B前后端、统计及原始源绝对路径/SHA分别见报告、`final32/freeze.json`、`postcleanup_reload.json`。
''')
print('Chinese report and evidence README written.')
