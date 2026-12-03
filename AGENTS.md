## 2026-12-03 前端发布SHA口径更正，实际末轮选择与缓存保持

先前文字误把finished.json中的验证最佳checkpoint_sha256写成末轮SHA。该字段在显式末轮选择之前生成，对应保留的validation_best.pt。真正固定epoch60/2340更新部署与匹配缓存始终使用A 7b47a17af878c419bbc4b29899806a46b990c93a67ea46ca1872ab4f621b70ae、B 143f4741b10335a4dc8f0141c9d6d975d5022f35c1e5cf47df5ee4ba206eb1f7。两组milestone/last/best软链接与cache index实际SHA逐一核验；无模型覆盖、无重选、无追加训练。此前e0edff32/f1b85b97是验证最佳身份，不能用于本轮固定末轮部署。准确路径/年龄与回执见front_geometry_selected_identity.json和各deployment_selection.json。

## 2026-12-03 两前端60轮完成，补齐先前被Git忽略的数值证据

21:44 A/B前端均60轮/2340更新完成，6新纠偏1160合法tick在各前端均60独立有效更新；A末轮SHA e0edff3210d4259d4bd73a1f4140df5a58a2721a7c05310ab1eda90b3700aa35，B f1b85b97fe4fca8d089a65565f92f21464a37a2cb6edce9358c0541ed4cd1564。匹配缓存与后端仍在运行，不能称完整学习结束。两条并行链及之后各8自主开发保持，最终32未打开。

发布复核发现，已有manifest中的226个轻量npz与3个日志被仓库全局ignore排除，先前提交并未包含这些229文件。现显式补齐101988508字节，最大单文件1662433字节；逐文件SHA与既有清单核验。原始HDF5/RGB-D/视频、大权重和大缓存仍留本机。此修正只补齐既有证据，不修改成绩或新增物理机会；详细回执publication_numeric_repair_20261203.json。

已完成的前轮几何后端16自主回合重新评分：A/B近60mm位置估计P95分别0.644/0.640mm，全程最大stale30/24拍。真值只评分，不输入策略；近孔估计误差不支持将全部近孔失败统一归为失锁，当前完整前端几何自主结果仍待产出。原实际成绩A0/8、B1/8保持。

## 2026-12-03 B前端60轮完成，完整学习继续并行

21:34 B真正H12前端完成60轮/2340更新/4680轨迹访问，末轮SHA f1b85b97fe4fca8d089a65565f92f21464a37a2cb6edce9358c0541ed4cd1564；当前生成84源K3匹配缓存，后端60轮尚未完成。A H24/K6前端仍在训练。ETA已纳入实际缓存帧吞吐与历史相同数据后端用时，当前预计完整学习约22:22，保守仍22:15–22:45；不含后续自主开发/终测，不是保证。

独立暂存的失锁修复部署变体真实加载新B前端，在旧坏训练历史前135帧重放与修复缓存、可学几何嵌入逐值一致，实际触发一次重初始化；模型参数SHA与训练profile保持，部署profile单列。错误身份与首拍之后切换被拒绝。只CPU门禁，完整GPU控制器与自主收益尚未验证，未安装或启动变体。

旧离线批量规划只支持H24/K12；新增暂存版本支持H12/H24、K3/K6/K12，用相同逐行噪声流批量运行独立规划条件，因果历史仍逐拍完整重建。114项针对性回归通过；首次10失败中9为测试H12合同缺prediction_window、1为异常文本不兼容，均已修正，首次回执保留。真实新B/13帧历史CPU DDIM16检查含prefix/gap与batch1/2/8，最大差9.54e-7rad。尚无GPU或完整缓存加速实测，也没有改变活动缓存实现。当前两GPU owner保持，终测32仍未打开，正式A/B保留。

## 2026-12-03 传感失锁离线修复候选，未进入活动训练或自主控制

84源估计评分发现两旧训练历史长时间lost：layout10_train_28817028与r05_A_layout10_train_28817025_phase_transport，近60mm估计位置P95为163.42/161.75mm、最大stale158/237拍。新增6纠偏近60mmP95仅0.652mm。真值仅离线评分，未输入tracker/学生，不能将整体失败统一归为这两条历史。

独立候选在lost且stale≥5、有≥40红色深度点时，仅用当前传感点做CAD重初始化，至少间隔12拍，接受RMSE<4mm且P90<6mm。两坏例各一次恢复，近60mmP95降至0.700/0.661mm；两训练对照同步保留。84源独立缓存中72条原轨迹因全程stale<5而精确复用，12条触发历史（3已在pilot、9新重建）均登记一次接受；78训练/6验证及所有标签保持。冻结原78训练估计几何归一化，未用验证统计。近60mm全部训练7616帧位置P95为0.661mm、最大0.754mm；验证563帧保持P95 0.685mm。它们是固定历史上的离线估计结果，不是新自主成功率。

隔离代码验收对两坏例和一新纠偏共1458帧通过：实际packet入口的52条件与缓存逐值一致，episode重置一致，未登记阈值拒绝；CPU-only、0新物理/0优化器更新。代码仅暂存在staging/reinit_integration，活动A/B60轮训练、缓存和控制器均未热改。重初始化有约0.5s尾延迟风险，尚未给出实际控制周期下触发时延。后续采用取决于当前完整自主结果和独立部署验证；最终32仍未打开。

## 2026-12-03 20:47前端几何A/B并行学习启动

两条正式链均从原登记父本重新初始化，A H24/K6、B H12/K3，各前端60轮→新SHA匹配缓存→后端60轮；一次性gate更新不计入。持续检查已证实正式EMA几何分支非零、同对照数据/归一化/采样deck一致。21:12读数B完成32轮、A26轮，未完结；依据当前epoch吞吐加前轮同数据缓存/后端尾段，估计完整学习22:15–22:45完成，不含自主开发/独立终测，不是保证。两GPU owner之外未启动额外GPU科学作业。

graph对照补充限制：16组初始采样RNG一致，但首个实际计划均不逐值相同，最大0.01632887rad；仅14组数值初态逐值相同。没有记录到足以隔离原因的同条件在线重放，不能把后续成功差归因graph，离线同条件门禁也不证明在线输入相同。结果保持A0/8、B1/8，无端到端加速证据，未晋升。

已有两训练历史各120帧CPU估计并行探针，2lane按serial/parallel/parallel/serial次序、排除前12拍，全部条件与原缓存逐值相同。prepared-packet估计p50/p95为串行54.64/65.92ms、线程并行41.08/52.09ms；与两训练owner同时运行，排除HDF5转换/策略/GPU/物理渲染。仅潜在局部优化，未改变活动worker或部署调度，未称完整循环提速。终测仍未打开，本轮继续。

## 2026-12-03 graph完整自主对照闭合，前端传感几何学习已登记

同纠偏60完整权重，DDIM16 CUDA graph对照A0/8、B1/8（005），16合法完整、未知0。相对eager各1/8：A丢1；B胜1负1。16可观测初态均1e-5内，14逐值相同，物理独立执行不保证隐藏状态相同。完整观测到下一观测p50/p95为A145.40/265.32ms、B149.22/260.28ms；相对eager115.78/267.80、118.01/271.06ms没有端到端提速证据，不将离线predict约3–4%改善外推，也不能将独立物理结果归因graph。新学习不启用graph。

几何前端A H24/K6、B真正H12/K3各登记前端60轮和匹配后端60轮，回到与纠偏60相同父本、78训练/6验证、原30动作/本体归一化、DDIM16和原监督。仅新增真实RGB-D/FK/CAD估计52维到512规划条件的可学分支；零初始化末层保留原计划。后端按新前端SHA重建缓存并匹配学习。84估计缓存含78精确复用和6新历史重建，归一化仅78训练，全部6新历史在线重放逐值一致。

两组真实门禁已通过：原参数/归一化保持，初始化条件/计划/采样RNG一致；各2个一次性真实更新有有限非零分支梯度，严格重载计划一致，串行/dense/B2最大差不超过9.54e-7，未来和lane隔离、缺失/畸形拒绝通过。gate01仅检查CPU RNG，补充gate02修复并核验CPU及所有已初始化CUDA RNG保持；历史gate01保留。门禁更新不进入正式60轮、没有新物理回合。正式训练尚待启动，不能写成性能改善。

最终291203200–231仍未打开；正式旧A/B、旧数据和失败均保留。仅普通发布大仓feature/tight-state-foundation，第二仓不操作；本轮继续。

## 2026-12-03 完整纠偏学习与16自主开发闭合，不晋升

A H24/K6、B真正H12/K3各前端60轮/2340有效更新、后端60轮/7441更新；78训练/6验证、原30归一化与DDIM16保持。新前端SHA绑定新K缓存；6新后缀1160合法tick在每组前后端各60不同成功更新，后端全17773合法tick也恰60。A26/B35弃用尾步不计。12月3日20:20:31两学习owner均回收；包含首次中断的认证owner并集97.413分钟，跨度100.266分钟，恢复owner并集92.544分钟，非GPU小时。

新完整自主开发A/B各1/8（均004），16合法完整、技术未知0、碰撞拒绝0；相对本轮此前A2/8/B3/8无改善，不晋升。持稳/近60mm/15mm/首子目标：A7/5/3/3，B8/7/4/1；A有2例首子目标后失败，B有3例近60mm未进15mm和3例15mm未达首子目标。16可观测初态均在1e-5内，4逐值相同，不声称隐藏状态精确重放。完整观测到下一观测暖机后p50/p95：A115.78/267.80ms，B118.01/271.06ms；逻辑60Hz仍非墙钟实时。

实际DDIM16 CUDA graph门禁已完成：同真实训练历史、1/2lane、两角色计划与RNG逐值一致；完整predict中位仅约3–4%改善。首次gate因返回值解包错误在capture前失败，独立attempt02修复，失败和回收保留。完整graph自主对照正在运行，尚无端到端提速结论。下一学习方向为真实RGB-D/FK估计几何进入前端规划条件；新增6训练历史估计缓存正在构建。独立终测291203200–231仍未打开，正式旧A/B保留；本轮继续，仅普通发布大仓，第二仓不操作。

## 2026-12-03 续训显存保留阈值中断，完整状态恢复中

18:45两前端同时触发VRAM reserve，非OOM；旧attempt01均回收，A完整4轮156更新、B5轮195更新。新recovery01按完整检查点恢复原参数、EMA、AdamW及RNG，60轮总预算不变；A26/B35未检查点尾步另存，不计恢复模型年龄。显式加入既有空闲CUDA缓存回收，4GiB阈值保持；10个真实载荷负例与已有allocator检查通过，实际恢复后继续更新。初始来源清单差异仅恢复守卫/编排/报告文件，数据/损失/模型/采样/预算一致核验。训练未完成，20:00–20:30为先前估计待持续吞吐更新；最终32仍未打开。最新集中报告AB_NEXT_STAGE_20261203.md。

## 2026-12-03 真实纠偏16机会闭合，完整A/B并行续训中

新训练291203100–107的16机会全部合法完整、未知0。A专家救回2/8另1例无接管成功，B专家救回4/8；6成功后缀共1160合法标签（A218/B942），不能当自主成功率。实际交权与2tick排除、命令/达到q、100mm布局独立复核通过；采集未输出配对初态文件，不声称初态逐值相同。旧72加6新纠偏形成共同78训练/6验证，原30统计保持。一次缓存资源链接失败保留，新恢复缓存84源完成；18:40启动A H24/K6、B H12/K3，各前端60轮→新SHA匹配缓存→后端60轮，两owner并行，固定末轮。首轮吞吐估计今晚20:00–20:30完整学习完成，尚未完结；终测291203200–231未打开。本轮继续，不重启历史机会，仅普通发布大仓。

## 2026-12-03 传感反馈32开发闭合，学生纠偏采集进行中

四后端各8轮/918更新完成，A/B并行350.173秒。完整自主A对照/几何均0/8，B对照0/8、几何1/8；32合法完整、最终未知0，不晋升。保留A一次300秒动作前启动失败及全部物理失败。选A匹配H24/K6与B真正H12/K3，在新训练291203100–107登记16纠偏机会并并行执行；专家救回另列，不算自主。H12实际载荷继续学习与54回归通过。终测291203200–231未打开；大仓阶段证据更新，第二仓未操作。集中报告research_docs/AB_NEXT_STAGE_20261203.md；本轮尚未完成，不重启历史机会。

## 2026-12-03 H12训练与16开发完成，传感几何对照进行中

真正H12各前端8轮/288更新、后端8轮/918更新；完整学习并行重叠29分43.67秒。开发A-K6 0/8、B-K3 3/8，16合法完整、最终未知0；B一次动作前启动挂起保留并按登记重试，无物理失败重跑。B小样本不晋升。下一项H24共同起点传感几何52维后端与等更新各8轮，A/B两owner并行；78源缓存与650帧重放通过，实际新候选自主尚未评估。终测291203200–231未打开。报告research_docs/AB_NEXT_STAGE_20261203.md；新基线已取消，历史机会不重启。

## 2026-12-03 A/B匹配开发闭合，真正H12待训练

大仓已发布494d058b，保留协作C。匹配后端16/16合法完整、0技术未知；A-K6 2/8、B-K3 1/8，成功总数未增，不晋升。两owner并行实际约6分41秒并回收。H12直接12槽与45-token后端实现，109检查通过；新独立各8前端/8后端登记，尚未完成训练。终测291203200–231仍未打开。报告research_docs/AB_NEXT_STAGE_20261203.md；历史下文不得重启。

## 2026-12-03 A/B 提频开发与匹配后端阶段发布

48个完整自主开发：A K12/6/3为0/2/1（各8例），B为1/0/1。A-K6/B-K3匹配缓存和各8轮918更新完成，固定末轮待自主评估；H12尚未实现，独立32终测未打开。新基线取消。12月2日传感专家桥接代码/证据与本轮代码/证据同时发布，保留远端C协作提交。报告：[AB_NEXT_STAGE_20261203.md](research_docs/AB_NEXT_STAGE_20261203.md)。

## 2026-12-02 传感状态接冻结专家已闭合

root `outputs/visuotactile/run/sensor_expert_20261202_01`，接续226b0f12。三路真实RGB-D＋CAD表面配准＋编码器FK，重建140维actor、独立估计阶段，冻结本地Play2Perfect专家SHA7e61015dad660430ab07bab4f715c90c6f76b84cc358da6be81319a6aee09990，SAPG50、60Hz控制/120Hz物理、既有臂0.5/手1/2rad/s执行器。真值只评分/诊断，无真值预热或接管，无动作/估计网络训练，触觉不入控制。

2原生正控成功；新开发291202100–107估计8/8。冻结新291202200–215原生/估计均16/16，共42合法完整回合，无技术未知/碰撞拒绝/重试。16配对全部可观测初态与首目标逐值相同，实际100mm位移核验通过。两臂输入噪声链不同：原生保留状态噪声/延迟，估计不重复加入；物理和动作路径相同。窄分布＋固定CAD/夹具方向/相机标定下传感可用，不外推真实硬件/广分布，不归因历史编码器；保守配对95界±23.96pp，不证明等效。

24估计回合8167拍独立阶段重放通过；23例实际actor逐值一致，首pilot实际actor日志位置未修正且缺goal/time字段，不能伪称完整。正式5755拍位置中位0.502/P95 19.701mm，近60mm阶段P95 0.697mm；96拒绝更新、最长保持7拍、2拍阶段差。开发101局部配准20mm漂移，同已有传感帧重初始化降至0.69/0.43mm，仅离线诊断。稳态估计中位21.50ms，未达60Hz墙钟实时。

5owner/worker/monitor均回收，科学跨度24.30分钟、owner合计20.94分钟非GPU小时。报告 `research_docs/SENSOR_EXPERT_BRIDGE_20261202.md`，轻量证据同名evidence，原始numeric/稀疏RGB-D/视频与冻结源码在本机。0删除、0权重覆盖、0历史封存读取、0外部推送、第二仓0访问。已消耗本轮不重启；下一项仅建议局部失效重初始化和真实延迟/吞吐验证，不自动加实验。
## 2026-12-02 C已闭合：TransDex编码器架构迁移，未加载作者点云预训练权重

C独立工作树`outputs/worktrees/transdex_C_20261201/bc+rl_RSS`，run`outputs/visuotactile/run/transdex_C_20261201_01`。公开B32复评：已证实严格成功1/32，26合法完整（1成功/25物理失败）、6技术未知、0碰撞拒绝；未知008–011及014–015，不能当已知物理失败。末轮前端60/12360、后端60/48720；SHA分别cc77d0e532ac92b3b6396f8ea3dc73d0719b4e8602e3f55fbbea97678a8330b9、ff6801066eeade412ded2d62f92ffbc5eab3fe51acafe678bfa28bd8d959071a。合法配对C独胜1/B独胜4/同成0/同败21，不晋升。B只读历史6/32，无新B运行。

原3次启动后8完整/24未知；19个C自有跨session孤儿精确回收，监督器修复后仅20个从未准入/动作的家族追加3次纯启动（总6次），明确事后偏离原上限，全部失败保留；4个动作状态不明机会不重跑。55worker尝试，30实际reset核验通过、26完整15916拍；16owner原退出回执缺失不伪造，当前无C进程。310在线源SHA及262真实源SHA保持；大权重、原始传感/缓存保留，无释放空间声明。报告`research_docs/TRANSDEX_C_RESULT_20261201.md`，证据同名evidence目录。模型/32机会/有限session已闭合，不据结果追训、不重启。仅向既有大仓feature/tight-state-foundation普通推送，第二仓零访问/写入。保留其他团队历史和并行提交。

## 2026-12-01 逐拍V近孔回退诊断已闭合，保留执行器

root `outputs/visuotactile/run/vitacformer_retreat_20261201_01`，接续12426ab3；固定seed1 V SHA30d884af770c65d13c730994545c4d8d14cbcd1f5912b3498b23bd3294b0bd23，模型更新0、执行候选0。28851000/006被元数据审计证实曾作历史终测，排除；固定6训练family28817000/004/008/016/001/002全部合法601tick，0/6严格成功，持稳60mm6/6、15mm0/6，最近后5/6退出60mm。槽0/绝对锚点/原生投影/请求与两子步目标逐值核验；近60mm重叠两块臂修正余弦<0为0/783，未支持平均变体。000第一次退出60mm时V与掌仍朝孔，掌内旋转先使关键点距离回升；004与000后期同时存在持续离孔命令及掌内运动，不能归为单一接口错误。

2个预登记接管臂：000未触发、原V自主成功602tick；004于252实际交权，屏蔽252/253，99专家tick/97合法诊断tick，351严格成功。实际共7完整自主+1接管，8/8合法，10worker尝试含2次动作前技术失败。两家族可观测初态逐值相同，但物体第73/70拍已差>1mm；004交权处差17.219mm，只有一次实际可救，非精确反事实；历史B72救回另列。标签入池0，8留出开发291201000–007仍封存、派发0，不重开历史终测。

报告 `research_docs/VITACFORMER_RETREAT_20261201.md`，轻量证据同名evidence目录；原始numeric/完整100槽块留本机。2owner/10worker均有退出回执并回收；科学墙钟12.54分钟、owner合计11.41分钟，非GPU小时。V/正式A/B五权重及归一化保持，无删除/释放声明。15项聚焦检查与8例公开数字命令链复核通过。只普通推送mao455/bcrl_visualTactile既有feature/tight-state-foundation，第二仓零访问/零写入。下一笔仅建议近孔持握/滑移对照，等预算普通示范/纠偏数据对照尚未授权；不重启闭合session。

## 2026-12-01 ViTacFormer逐拍执行、新seed1训练与新32闭环已闭合

实际root `outputs/visuotactile/run/vitacformer_execution_20261130_01`，接续a26c50c、适配a2b8a17e。作者d947882只读，公开首层seed1，256训练/6验证、60928合法锚点；60完整遍历/28560有效更新，每锚点恰60访问，45教师/15预测，无中断，固定epoch60 SHA30d884af770c65d13c730994545c4d8d14cbcd1f5912b3498b23bd3294b0bd23。

新291131000–031共96唯一机会耗尽：同新权重作者聚合10Hz 0/32、最新块60Hz 5/32、冻结B6/32。两V各31合法/1启动技术未知，B32合法；无碰撞拒绝。31合法主配对胜5负0同成0同败26，差+16.1290pp，bootstrap95[3.2258,29.0323]、保守精确95[-8.6151,36.2493]pp、精确双侧p=.0625；最新−B胜5负6同成0同败20，差−3.2258pp，区间跨零。不晋升，正式A/B保留。持稳/60mm/15mm/首子目标/严格分别作者11/5/0/0/0、最新28/25/12/9/5、B26/21/15/10/6；作者最早在抓持明显落后，最新仍13近孔未入15mm，非仅抓持改善。主比较同时改变聚合与查询频率，B比较仅整套策略结论。

旧12开发均合法、专家正控139拍成功；首层作者/真实历史0/2，最新10/60各1/2，末层两聚合各0/2，仅已打开两初态。真实块96拍后两聚合误差0；原生请求/应用/两子步目标一致不等于q跟踪精确。最新真实19124前向/19124拍；仿真60Hz并非墙钟实时。旧开发8例缺后加的端到端逐拍计时，未重跑；新62V合法例完整。

旧V实际unlink278路径/278独立inode，释放50.684818268GiB：13旧参数（含暂停独立副本）、3records、262RGB。不是移动/压缩，不累计历史。旧权重已删除，SHA非备份；旧成绩/轻量证据保留。新缓存软链解除且可从262唯一源重建，在线模型不需要训练RGB。清理后独立重载新V、完整B、池与262源全SHA通过，原400/唯一262/特征/正式A/B保留；整份跟踪文件退役0。

3科学owner、91worker尝试与monitor全部回收，21登记启动超时原因未明；正式84批，96机会74一次/11两次/11三次，每策略最多3次。科学墙钟11.062581h，owner并集11.062167h含等待失败非GPU小时。报告`research_docs/VITACFORMER_EXECUTION_20261130.md`、证据同名run目录。仅普通推大仓既有feature/tight-state-foundation，第二仓零访问/写入。原64未读，本轮与历史已打开终测不重启，不据结果追训。以下均为历史，不自动执行建议。

## 2026-11-30 作者 ViTacFormer 首层/末层两次训练与新32闭环已闭合，不晋升

实际root `outputs/visuotactile/run/vitacformer_readout_20261129_01`，接续c0a1467。固定上游d947882，正式训练直接复用作者ACTPolicy/DETRVAE/forward_pass/AdamW及原依赖余弦，作者聚合AST精确提取；本机只翻译真实三RGB、6x29本体、18x30力与100x29动作块。两头同读0或6是唯一研究变量。原错误力通道名称改为食/中/环/拇/小，数值/统计不交换。旧自写损失/优化器/余弦/平均四函数退役，整份跟踪文件删除0；历史聚合仅从固定c0a1467运行指定四个开发例。

共用seed0/ImageNetResNet18初始参数、256训练/6验证、60928合法训练锚点；各60完整遍历/28560有效更新，每锚点恰60访问，45教师21420步/15预测7140步，实际预测阶段LR步和占2.6706694%。首层epoch60 SHA ba3f8a508dbac1a2298af26dec4b1bd9101a8dc567e7f8514058965bbc7f88d6，末层e26f8ab5cbb18da4cfed019c93267520ea37fcaad914990e45fc9109c71df6a2。首层按用户暂停并从durable22600完整恢复，66条弃用尾步另存重做；末层未中断。固定末轮，没有按终测追加训练或选模。

新32家族291130000–031三策略共96唯一自主机会全部合法完结，无碰撞拒绝/最终技术未知。首层0/32、末层0/32、冻结B4/32。首层−末层0pp，配对bootstrap95[0,0]退化、保守精确95[-12.7976,+12.7976]pp；两V各对B胜0负4同成0同败28，差−12.5pp，bootstrap95[-25,-3.125]、保守精确95[-31.4207,+9.9509]pp，不晋升。阶段持稳/60mm/15mm/首子目标分别首层11/1/0/0、末层10/1/0/0、B25/17/12/7；原生60mm为stage0关键点最大距离，累计10次首子目标非连续。96真实100mm布局与96可观测初态配对通过，298冻结源及模型无漂移，V预测触觉/z0/禁用专家与后验通过。

旧V聚合开发四例均合法，旧/作者各0/2；仅说明两个已打开开发初态。新末轮开发28851006三策略均耗尽三次启动后未知，28851000三策略各601tick合法timeout；首层持稳前缺口，末层tick133持稳后未近孔。指令/执行器目标/实际q分开公开，不能把目标提交一致当运动精确或归因为某层。

原三lane开发启动play挂起后，在新32前登记最多2lane分批并修复每策略机会累计次数，仍各最多3次，无重跑物理失败或替换家族。第二开发family一次提前中断计入机会；底层原因未判定。全轮90worker尝试，新32为82批尝试（64完成/18启动超时），96机会70一次/18两次/8三次。11科学owner与本轮worker/monitor当前全部回收；历史train_first_recovery02缺monitor退出回执，不伪造时刻。科学墙钟17.8411h、owner并集17.6954h，含等待失败非GPU小时。

报告 `research_docs/VITACFORMER_READOUT_20261129.md`，轻量证据 `research_docs/evidence/vitacformer_readout_20261129_01/README.md`，两组权重与完整恢复在本机报告绝对路径。原400、262源、所有正式A/B/旧V/两新权重均保留，262原源全SHA一致；本轮不累计历史清理、不虚报释放。原64封存终测未读；新32已打开且机会耗尽，不重启。仅向mao455/bcrl_visualTactile既有feature/tight-state-foundation普通推送，第二仓零访问/写入，作者仓只读。以下均为历史，不自动执行建议。

## 2026-11-29 ViTacFormer 公开实现迁移复现已闭合，不晋升

本轮实际root `outputs/visuotactile/run/vitacformer_migration_20261129_01`。独立清理提交8a286d26，实删705历史路径/4.509827GiB；训练后另删262份本轮可再生RGB缓存/43.270359GiB，本轮967路径/47.780186GiB，不累计此前。原400、262真实源轨迹及全部正式A/B保留；262源第二次全SHA一致。

上游d947882固定ACT/CVAE/共享ResNet18/双向跨模态/未来触觉条件动作块，三RGB、6x29本体、18x30力、100x29命令；seed0、256训练/6验证、60928训练锚点，60完整遍历/28560成功更新，每锚点恰60访问，45教师/15预测，无训练中断恢复。固定epoch60 SHA841a3e8d931d65fc8bee287364dcba9398f934dba2143652bdf283b4bdf99f98，完整resume留本机。无姿态辅助或新DAgger。

新32家族291129000–031、64自主机会已耗尽闭合：V已证实严格成功0/32，冻结B4/32；各28合法自主/1动作前碰撞拒绝/3技术未知。28合法配对V胜0负4同成0同败24，差−14.29pp，bootstrap95%[-28.57,-3.57]，保守精确界[-35.32,+11.22]pp、双侧p=.125，不晋升。原报告器29软件完结对另含双方同次碰撞拒绝，勿称29合法自主。三个技术家族008/028/029各最多3次，021碰撞拒绝不替换；53worker尝试、24初始化前失败。23次>180秒精确回收原生play启动挂起，较登记1800秒上限为明确运行偏离，源码/模型/任务和3次规则保持。56合法自主实际100mm与禁用专家通过，293冻结源无漂移；9owner/全部worker/monitor均回收。科学墙钟9.1433h、owner区间并集8.7804h，含等待失败非GPU小时。

报告`research_docs/VITACFORMER_TIGHT_REPRODUCTION_20261129.md`，证据`research_docs/evidence/vitacformer_migration_20261129_01/README.md`。原64终测未读，已打开16只引用原汇总；不得据新32结果追加训练/选模或重启本轮。仅向mao455/bcrl_visualTactile既有feature/tight-state-foundation普通推送，第二仓零访问/零写入，作者仓只读。以下均为历史，不自动执行建议。

## 2026-11-29 ViTacFormer 迁移复现：新授权，清理阶段已验收

用户附件明确授权实际清理→固定作者版本迁移→从头训练→新32家族与冻结B配对64机会→发布大仓目标分支。清理已真实验收，正式新训练/评估尚未执行；不重启历史run或读取封存64。最新报告：research_docs/VITACFORMER_TIGHT_REPRODUCTION_20261129.md。第二仓继续零写入。

## 2026-11-28 正确布局完整示范与全量训练曲线已闭合

实际根 `outputs/visuotactile/run/tight_full_curve_20261127_01`。24条正确100mm布局完整专家、7698合法tick；30次reset含6次动作前碰撞拒绝，原请求24中22通过另2替补。旧池60family变62，不能称24全新family；未位移24及原400、全部合法池/历史模型保留。本轮新学生纠偏0、encoder/poseaux改动0。

同起点原池/加正确示范两条件；4DP各60/12360更新，4末段后端各60/48720，4中段后端独立各30/24360绑定DP30。固定末轮，末段每合法tick及DP纠偏原生入口槽最低60个不同成功更新；前后端SHA/归一化/真实恢复与弃用尾步另列。packedGRU仅显式离线执行优化，部署/参数/完整历史不变，8临时探针不计科学年龄。

224个唯一自主机会全部闭合，0/30/60加独立16：加示范A训练1→2→2/8、开发1→1→1/8；B训练1→2→3/8、开发1→0→2/8。新16加示范A/B均2/16，原池等更新各3/16；加示范A−B0pp，95%配对[-18.75,18.75]pp。不晋升，未达到50%。原64终测本轮未读；独立16四完整模型冻结后打开，不据其结果追加训练或选模。30owner子进程全回收；墙钟44.30h，认证owner并集42.90h，含等待失败而非GPU小时。

报告 `research_docs/TIGHT_FULL_CURVE_20261127.md`，证据 `research_docs/evidence/tight_full_curve_20261127_01/README.md`。本轮无新退役或空间释放，历史30删除不重复计。仅发布大仓mao455/bcrl_visualTactile既有feature/tight-state-foundation；第二仓持续冻结、本轮零访问/零写入。下轮掌内姿态辅助监督仅建议，非新运行授权；不重启闭合session。

## 2026-11-27 正确布局修正与等更新开发复测已闭合

实际根 `outputs/visuotactile/run/tight_correction_20261127_01`；32修前+32修后完整自主开发，8既有family28911000–007，原64终测本轮未使用。每次reset首动作前实测插入件/孔XY及有符号100mm位移；64例可观测初态/RNG消费通过。A当前1/8→纠偏0/8、旧数据等更新0/8；B0/8→纠偏1/8、旧数据等更新0/8。A−B -12.5pp，配对bootstrap95%[-37.5,0]pp，小样本不晋升。A持稳4→6但入门3→1，B持稳5→3；下一项建议追A近孔阶段最终命令/实际反馈，非自动授权。

本组训练family两家族各4机会，A3交权/3恢复/475合法tick，B1/1/256；A真near-never恢复1，B0。仅本组后缀入各自临时续训池，原400/228与231池和所有历史正式模型保留。4套完整模型各DP192/后端668成功步，最终checkpoint，同起点旧数据等更新对照；新合法tick曝光DP14–16、后端15，未称50。另两条历史B72共208合法tick实际A/B各DP62/后端188步，拟合改善但无泛化证明；中断B18弃用步另列。全部科学owner子进程已回收。

报告 `research_docs/TIGHT_CORRECTION_20261127.md`，证据 `research_docs/evidence/tight_correction_20261127_01/README.md`。只允许发布大仓mao455/bcrl_visualTactile既有feature/tight-state-foundation，第二个后来新建仓库持续冻结，本轮文件/分支/标签/PR/设置零写入。30退役路径实际删除，原Gitblob与canonical映射保留，其他项目/协作提交保留；不重复计历史空间释放。不重启已闭合session。

## 2026-11-26 原机复核完成：实际布局修正，真实never-entry救回已验证

本轮最早可复现错误为新训练24/开发8/终测64共96家族只登记layout元数据，实际narrow_reset未施加历史100mm插入件XY位移。原四组0/64与256机会保持，但不能解释为约定历史10cm分布终测；原报告顶部已更正。原登记入口configuration_for_layout与registry已绑定实际reset，未重跑终测或追加训练。16历史/父/新组件SHA、归一化与配套核验保持。

诊断root tight_machine_review_20261126_01。已知seed28851006：实际A父本未位移失败、修正布局首次/重复均成功；历史A130-50修正布局两次未成功，原专家两布局各2/2。不是泛化测试。36原技术未完成为9共享worker事件；220完整仍全失败，12/16退出时刻与SIGABRT底层原因未判定。

真实小试26机会15完整/11技术未完成，3实际交权：B72原训练family28817004于233交权/235首合法，327tick救回92合法tick；28817008于234/236，352tick救回116合法tick。两继续学生臂均失败但交接前已分叉，不能作精确反事实。另一中断分支含39合法专家tick，结局未知，原载荷保留。主池新增0、优化器更新0。旧180中13纠偏/8family在实际交权即满足同一屏幕，不能说整个旧池没有该阶段。两新后缀固定历史推理、源学生自重放和实际命令链核验通过；父/新拟合没有一致新后缀改善，无因果瓶颈定位，不自动整轮重训。

按依赖退役912路径，实际释放10.468266GiB；不重复计此前407.722GiB。round2基线303.655537GiB，17:21快照306.666183GiB，快照后轻量交付另列。400原专家/261唯一实际池及特征/完整模型/两救回与39tick中断输入均保留，所有成功失败核心数值与身份保留。原账本追加cleanup_machine_review_20261126表，逐文件birth/mtime、生成元数据、独立inode与分配块可查。

15owner均有退出回执，17:23终核无本次worker/monitor，认证区间并集42.16min含等待失败，非GPU小时；按容量共享，外部进程未操作。短报告research_docs/TIGHT_MACHINE_REVIEW_20261126.md、证据research_docs/evidence/tight_machine_review_20261126_01/README.md；无本轮Git推送。附件载荷未暴露，不认证其SHA。以下为历史，不重启已消耗机会。

## 2026-11-26 配对 DAgger：采集、四组件训练及64家族终测已闭合，不晋升

实际运行根 `outputs/visuotactile/run/tight_paired_dagger_20261122_01`，审计根 `outputs/diagnostics/tight_paired_dagger_20261122_01`。历史entry训练年龄不齐，按授权从共同180重建完整父本；A/B父本各DP60/7200、后端60/22763。本轮各DP60/10200、后端60/38400，固定部署epoch60，匹配本组新DP缓存；所选谱系DP17400/后端61163。终末8载荷核验每合法expert tick与DP原生纠偏入口槽最少60不同成功step；祖先、重复slot、padding、交接无标签与弃用更新不计。

共享24完整专家示范，25家族28尝试，失败／碰撞拒绝／替换保留。A/B各48学生机会：A25接管24恢复／准入6721tick、18未触发、5软件未完成；B28接管27恢复／准入7801tick、17未触发、3软件未完成。池A228/B231、各54家族。53次接管在触发时均held12=false，稳定持物近孔never-entry对准接管仍0，过门后0；不得把专家恢复或never-entry总数当该子群覆盖。

独立64家族28912000–063四套完整学生均0/64，新A/B与父本均无严格成功率进步证据，未达32/64工程里程碑。每套55软件完整、9未完成；256机会已消耗，220完整、36未完成、未派发0，不补跑。held12新A17/B12、父A19/B16，四套首次15mm／原生首子目标／插入均0/64。配对bootstrap均[0,0]是全零退化，辅助保守95%界均±6.6178pp，不证明等效。56波可观测初态通过、8缺初始化记录（不是观测不匹配），220完整轨迹RNG消费核验通过。旧24终测和小试直接引用，未重跑；新64已打开，不能据其结果追加训练或选模。

第58波tick325后RAM reserve异常、清理挂起约39小时，最终仅按精确身份清理自有进程并回收，记软件未完成；59/60各达原1800秒启动上限。所有主owner/worker/watcher及辅助进程已回收，watcher110项恢复通过。主只读monitor最后记录11-24 16:56:38(+08)，退出时间原因未知；历史collection owner退出回执缺失，结束时刻未知，不伪造。登记11-22 17:16:11至终测汇总11-26 09:51:03(+08)88.58h，认证时间并集79.413h（含等待／失败，不是GPU小时）。本轮按可用容量并行，不因外部GPU进程存在即暂停；未操作外部进程，不宣称零干扰或已测得持续提速。

终态报告 `research_docs/TIGHT_PAIRED_DAGGER_20261122.md`，证据索引 `research_docs/TIGHT_PAIRED_DAGGER_20261122_EVIDENCE.md`。主轻量包6734文件，另7份补充审阅／辅助区间／失败组装证据；原始池、历史基线、科学候选和失败均保留，大载荷留本机，无本轮Git推送。编码器读出因独立近孔缓存不足未拟合，未做四套重训。下一项仅建议先验证稳定持物近孔never-entry子群接管覆盖与可救性；不是新运行授权。以下均为历史，不重启已消耗的session。

## 2026-11-22 冻结终测、提前推进影响面与隔离接管小试：已完成

权威工作区仍为 `/home/CNS2025331827/docs/bc+rl_RSS`，当前工作树 `feature/tight-entry-phase-20261121`。24个预登记初态、四套完整DP＋Transformer共96次冻结自主终测全部合法软件完成；A 130-50→entry为5/24→2/24，B为1/24→4/24，B两批同向但未确立可靠优越性，候选不晋升。R2→entry新增50纠偏/334合法槽的同历史同噪声诊断已完成。原终测与同历史快照保持，不重跑。

本轮已只读审计180训练＋96开发＋96终测共372条轨迹、166219控制tick。A原5次成功在entry中全部未达首子目标；entry另5次过首子目标后失败原来全部未达，两集合不重叠。开发entry21失败中11从未入15mm门，其中仅5满足稳定持物近目标；提前推进不是整体退化的统一解释。原生确认是累计10次，非连续10次；下行/离门也会命中成功轨迹。

独立root `tight_alignment_pilot_20261122_01` 的4个原训练family×A/B×自主/接管共16机会已完整闭合。A自主对照1/4、接管臂0触发且2/4自主成功；B自主2/4、接管臂唯一触发1次并专家救回1/1，其余0/3。唯一B28817006触发前曾进15mm门，尚未证明never-entry子群可救；未触发两臂也分叉，不作精确反事实或泛化收益声明。15:59:02–16:24:38(+08)实际运行，owner/4worker/monitor均回收；冻结287生产源码、2入口包装、14保护文件SHA核验保持。

优化器更新0，训练池新增轨迹0；唯一专家后缀100控制/98合法tick只作隔离诊断，所有capture admission blocked，不入DAgger训练池。暂缓整轮重训；下一步仅建议验证历史从未进15mm门、稳定持物近目标但对准停滞的接管覆盖与专家可救性，本轮不扩种或重启旧session。

最新报告：`research_docs/TIGHT_PREMATURE_SCOPE_20261122.md`，前轮完整结果：`research_docs/TIGHT_ENTRY_FINAL24_20261122.md`。两轮全部可复核轻量证据分别在对应evidence目录，包含完整CSV/JSON、逐tick数值、原始数值审计输入、源码、日志与SHA；原始HDF5/视觉/大权重/缓存/视频留本机，192个小.pt仅RNG状态。用户已确认此发布范围；仅推 `origin/feature/tight-state-foundation`，无force/upstream。以下均为历史阶段，不得以“终测未完成”等旧描述重启已完成实验。

## 2026-11-22 入口相位修复：训练与96例开发完成，阶段发布

当前工作树 `feature/tight-entry-phase-20261121`，实际训练/开发源码90b0a7c。A/B DP各7200更新、选6000；配套后端各22763、选20108/20490，各自新DP nominal缓存完整。选中DP的新50条/334合法入口槽均50有效成功step，全150条/956槽均50；祖先、重复slot和9条弃用更新不计。96/96自主开发软件完整且合法，16/16可观测初态配对通过。独立开发原R2 A0/8→2/8、B3/8→4/8，旧成功仅保留1/3；历史回归A2/8→2/8、B1/8→3/8，旧成功保留0/3。不可把成功总数增加解释为全面保持/因果恢复。

本次用户明确要求将源码、流程与数据证据更新GitHub；按项目规则仅推 `origin/feature/tight-state-foundation`，无force/upstream。公开JSON/CSV/逐更新压缩回执、原始审计与哈希清单，原始HDF5/视觉载荷/大权重/缓存/视频留本机。此前授权清理的232历史脚本配置及37段仓库视频同步记录，历史Git blob可追溯。当前没有本轮训练/开发进程；原尝试及已完成96例不重启。

入口同历史同噪声分层误差、新短诊断自重放及冻结后终测仍未完成，预留28851000–007未打开；本次发布不是原任务全部完成或候选晋升。主报告 `research_docs/TIGHT_ENTRY_PHASE_20261122.md`，可离线复核证据 `research_docs/evidence/tight_entry_phase_20261121_01/README.md`。以下日期记录均为历史，不能覆盖此状态或自动重启旧session。

## 2026-11-19 A/B新增逐tick至少50曝光：当前授权与准备

最新任务授权四组件从各自72父权重继续训练，同130池，每轨≥50有效访问、每合法expert tick≥50不同optimizer step新增曝光；祖先/重叠slot不计。新显式覆盖采样、正权mask逐步去重ledger和选模门槛已实现，67项聚焦测试通过；A/B各27508合法ticks预检覆盖，尚未完成训练。预登记60完整deck、仅达标checkpoint可选，DP先完成后刷新各自后端缓存，无encoder/DAgger/RL。详见TIGHT_EXPOSURE50_TRAINING_20261119.md和configs/experiments/exposure50。旧轮“停止/不再训练”不限制本次明确授权；原实验身份/截止不得重启。

## 2026-11-19 B冻结DP对照完成：不晋升

仅后端130训练完成4839更新，验证选中epoch13/update4200；DP72及归一化冻结。48例完整三方自主评估完成，训练/开发成功72B=1/8、0/8，joint130=2/8、2/8，frozen130=1/8、1/8；冻结候选丢失基准唯一成功训练seed28817016。开发hold60=7/8、5/8、4/8，不支持固定DP即可保留能力。新58离线arm/hand改善34.6%/24.2%，没有稳定闭环晋升证据；优先后端保持/反馈，encoder仅未来受门槛probe候选。本轮19保护SHA保持，所有自有GPU进程退出；资源中断额外尝试均保留，165旧视觉缓存无损归档释放6.3303GiB，历史复现先按清单恢复；当前136缓存未归档。无新DAgger/encoder/初态/控制改动，不自动重启或扩展。完整证据见[本轮报告](research_docs/TIGHT_FROZEN_DP_B_20261119.md)。

## 2026-11-19 选中曝光与感知表征审计完成

唯一工作区仍为bc+rl_RSS，采用72阶段完整A/B；130候选未晋升。本轮CPU诊断、0策略更新/0新DAgger/0新Kit。30个祖先checkpoint和真实日志重建：130候选A/B DP新轨最低24/14访问，选中后端3/15；并非每条轨迹或每合法tick都≥50次。A/B DP尚有2/10个合法tick零slot，不能用重叠窗口或未选中更新补年龄。

216个family隔离probe回执、四模型真实完整历史推理及有界输入干预；多模态改善厘米级几何读出，未证明精确插入能力或encoder是唯一瓶颈。视觉/力确实影响预测；训练family自主亦不可靠，组合拟合与闭环保持优先。原72/130模型、数据和归一化保护身份不变。完整指标、曲线、逐tick采样回执、历史梯度不可恢复的限制及复现命令见[本轮审计](research_docs/TIGHT_REPRESENTATION_AUDIT_20261119.md)。不自动执行提出的训练或encoder对照。

## 2026-11-18 工程统一：唯一当前入口为原 bc+rl_RSS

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

## 2026-11-18 状态退步接管＋130共同池周期已完成：保留72完整A/B

root `tight_recovery_20261118_01`，09:03:00–13:58:52(+08)，4h55m52s；CPU收尾13:59:22。8机会pilot＋32完整正式机会，共25专家救回/4255合法tick，共同池130仍30family。实际pilot8、正式两波16lane；32lane RAM中断保留。新入口23近孔/2抓持，首24共600tick、屏幕到合法动作4tick；旧29均在当前退步屏幕命中前已接管。不是首次因果错误真值。

A DP实际/选2280/2280，B2090/1330；后端均5811，选A966/B4839。各自72父pair、原30每deck3次、其余纠偏1次，4GiB冻结缓存，按新DP刷新后端。A旧72完整命令误差+4.28%，B−5.19%；原早期均改善仍未保证闭环保持。

64实际配对：训练8 A2→1/B0→2，开发8 A1→0/B1→0。A保留1丢2，B新增2训练成功丢1开发成功；B开发hold60为7→1。首次16lane成功后一次RAM中断，剩余6波8lane完成；一次启动依赖错误保留，截止不变。七物理波实际初态检查通过，非隐藏状态精确重放/独立终测。98聚焦检查、279源码/16保护hash通过，所有自有GPU/CPU工作退出。

不晋升、不追加训练/采集；72完整基准、130合法池与候选保护。下一项仅建议冻结72 DP的匹配后端有界学习对照；首子目标后8个未触发失败是次要覆盖限制、恢复性未证明。报告和`evidence/tight_recovery_20261118/{final_decision,closure}.json`为最新终态，下面均为历史。

## 2026-11-18 首个32机会闭环周期已完成：保留72完整A/B

root `tight_cycle_20261118_01`，01:59:40–05:17:12(+08)，3h17m32s。32能力诊断＋32真实并发采集(29接管全救回/3未触发，5946合法tick)＋105共同池A/B完整训练＋64同波配对自主全部结束。30独立family不变；新29多为早接管/正常后缀，未证明覆盖关键晚期偏离。训练/开发能力均不可靠，不支持主要缺初态。

同波训练8：A72 1→0、B72 1→1；开发8：A0→2、B2→1。A新增2丢1、B新增2丢3，原成功无保留，持物60总数下降；小样本不宣称显著。DP各40遍2120更新，选A15/795、B20/1060；后端A20/3261选4/657、B23/3745选20/3261。4GiB缓存显式启用，按新DP刷新后端；不能把实际全部更新算作选中模型年龄。

不晋升、不启动第二批、不自动加epoch/约束/采集。当前正式来源仍`tight_long_20261117_01/round05/learning`完整A/B；保留105/76/所有必要候选。下一项建议调整真实偏离初现时的接管覆盖和首合法标签阶段，非重复容易正常后缀。278源码及保护身份、32聚焦检查通过，所有owned训练/Kit/监控退出。集中报告`TIGHT_TRAINING_DIAGNOSIS_20261116.md`首节和`evidence/tight_cycle_20261118/{final_decision,closure}.json`为终态；以下运行条目是历史。

## 2026-11-18 A普通采样对照完成：两种续训均未恢复完整能力

接续49b8bf1，A普通v2实际DP494/后端369更新，父72完整pair、固定76、统计、初始RNG、优化器与学习率匹配强化终点；强化历史验证选模偏差保留，属于条件预算对照。原示范390 visits/119189早期slots逐一相同；纠偏首24tick系数17.36%→11.10%。4GiB hotset显式启用，后端输入按新DP刷新，无旧策略标签/蒸馏。

四波6lane共24条完整开发结果：72 A1/8、强化0/8、普通0/8，hold120为3/5/3，首子目标初态2/0/0；实际初态检查通过，非新盲测/非严格漏斗。基准002成功260tick，两候选失败；历史006成功在新6lane连基准也未复现，不混合旧2/8。普通在相同真实历史上也没有普遍更接近基准，去除强化不足以解释/修复退化。

00:04:01–00:51:41(+08)闭合，含一次无学生动作的rl_games导入失败及Kit挂起；原失败保留，同截止修正vendored PYTHONPATH恢复评估，无重训。训练/重放/全部owned Kit与monitor退出，279源码/保护hash和完整pair通过，18项相关检查与脚本编译通过。无新DAgger/B训练/损失/网络改动/删除/晋升，保留72完整A/B及所有候选。下一项仅建议普通采样下DP降学习率的单因素保守更新，尚未执行，不自动重启。详见集中报告首节与ordinary76_A/{results,model_match,exposure,same_history,closure}.json。

## 2026-11-17 首次策略分叉诊断已完成（接续c7eac52）

0训练/0新DAgger/0网络控制改动；保留72完整A/B和76合法数据。原三个丢失成功配对tick0策略先变，物体>1mm分叉70/64/64，72处无队列/历史断裂。一次8lane×121tick补录+完整前缀同输入交叉推理，自重放命令最大误差<1e-6rad；参数改变早期输出已证明，正常闭环反馈放大已测量，未证明某个采样因素单独致因。固定76原早期监督系数不变，纠偏入口系数约11%→17.4%；不能说旧监督被slot计数挤掉。A002候选反而更早抬升，三例不是同一种抓取失败。

新root tight_fork_diagnosis_20261117_01_recovery01已关闭；首root在Kit物理前CPU线程准入失败，保留证据。同一截止下仅一次真实捕获；replay初次cuDNN精度不匹配已保存，replay_fp32修正无部署修改。所有owned worker/monitor退出。详见集中报告首节与fork_diagnosis/{original_chain,same_input,exposure_objective,closure}.json。下一轮只建议有界早期输出保留正则的匹配训练对照，尚未执行；不要自动新增训练/采集或把截断诊断计入成功率。

## 2026-11-17 首次策略分叉诊断（进行中）

接续c7eac52，禁止本轮新增DAgger、延长训练或改网络。原三丢失成功配对先按0-based控制tick分析DP/残差/投影/真实执行与历史连续性。原numeric/plans/video不含真实逐帧深度或冻结视觉特征，不能直接重算完整输入历史；登记一次8lane、121tick配对补录（seed28824002/006各四完整策略），截断只作诊断，不加入成功率。新root tight_fork_diagnosis_20261117_01，2小时总界、单次Kit启动最多20分钟、输入载荷最多4GiB，保留12GiB磁盘/10GiB RAM/4GiB VRAM余量。完整pair及76不改；同输入从tick0保留实际外部历史与原规划相位，每模型重算自身潜变量，先核对self replay后解释跨模型差异。

## 2026-11-17 fixed76已闭合：不晋升，无新DAgger

实际19:21:13–20:58:09(+08)，96分56秒，训练/离线/四波32次完整开发均结束；全部自有worker/monitor退出。A72成功2/8→候选0/8，B72 1/8→0/8；hold120各保持4/8、6/8，首子目标A3→0/B3→2，实际可观测初态配对通过。不是统计显著结论。DP实际A874/B722、选494/342；匹配后端实际2170/2411、选369/2048。4GiB hotset正式显式启用；磁盘中止和一次完整状态恢复证据保留，原截止未变。

入口监督曝光增加与训练池拟合改善尚未转成完整自主收益。三个丢失成功配对约70–80tick开始几何偏离，命令/关节更早偏离；不能归为单纯缺数据，未证明新的可恢复覆盖缺口。本轮不加epoch、不采新DAgger、不替换72完整A/B。原76合法数据、所有科学候选及72归一化/配置/来源保留。最新结论见TIGHT_TRAINING_DIAGNOSIS_20261116.md首节与balanced76/completed.json、closure_audit.json；下方准备/运行状态均为历史，禁止自动重启旧服务。

## 2026-11-17 fixed76：磁盘守卫停止与显式恢复

两DP已完成A874/B722更新（分别选择494/342），A后端已完成2170更新。
20:19原attempt因磁盘低于12GiB在B后端中止；原failure/日志/检查点保留。
依赖检查后回收5个I/O profiler临时last权重，释放分配空间5,823,455,232字节；
保留profiling日志、首步梯度、结果及SHA清单，不再能直接从这些已删权重复算最终参数差。
清理不涉及72基准、76数据或任何科学候选。
新attempt recovery02从B durable1170更新/epoch10/group52恢复model、Adam、采样和CPU/CUDA RNG，
恢复校验通过；4条未提交更新日志另存，不算独立有效新更新。六小时总截止和四小时训练截止保持。
后续离线及8初态四策略开发已排队；没有新闭环结果、DAgger或晋升。
证据：balanced76/profile_weight_cleanup.json；本机recovery02/recovery.json与training/restore.json。

## 2026-11-17 fixed76 bounded onset-exposure candidate — preparation

Current authorization supersedes the completed profiling-only scope. Preserve selected72
full A/B pairs, all valid76 and original400. Diagnose existing numeric evidence first;
then one candidate with explicit4GiB frozen-feature hotset, unchanged native physics,
control, architecture, targets and complete histories. Only correction planning-start
allocation changes: half in first24 legal expert ticks, half remainder; original grasp
anchors and geometry RNG preserved. Same episode weights, losses, optimizers and phase
stopping policies. Each DP cap40 traversals/1520 updates; refresh corresponding backend
inputs, then paired complete-policy development on28824000–007. Opened final20 are
analysis-only, never new training/development. Conditional DAgger requires later evidence.

Actual root tight_balance76_20261117_01_recovery01; initial preparation failed on optional
source_data.json before any optimizer/Kit work. Original fixed six-hour deadline retained.
New outputs budget6GiB,12GiB disk reserve, original data/features reused without copies.
No claim of training or autonomous improvement yet. See concentrated report and
research_docs/evidence/tight_long_20261117/balanced76.14 focused tests pass.

## Current override — 2026-11-17 bounded DP I/O diagnosis

Latest explicit instruction permits only same-state short DP profiling and one
bounded immutable-feature I/O optimization, with real validation and semantic
parity checks. No full long training, DAgger, backend training or autonomous tests.
Use an independent diagnostic root; preserve selected72 pairs, valid76, original400.
Read the top of TIGHT_TRAINING_DIAGNOSIS_20261116.md and dp_io_profile evidence.
Completed baseline224/hotset224 and preregistered reverse56 each; no own trainer
remains. Earlier interrupted70 updates are separate evidence. Stage/read gains
are measured but storage-service variability prevents guaranteed long-run scaling.
Exact input/sampling/RNG parity; tiny floating residuals, NOT bitwise equivalence.
Hotset stays explicit diagnostic opt-in; formal default and selected models unchanged.
No automatic further training/DAgger/backend/evaluation from this completed check.
Historical publication-only restrictions below are superseded only for this scope.

## Current override — 2026-11-17 publication audit only

Pause expansion of training and DAgger. Completed experiment outputs are preserved.
This invocation exports lightweight evidence and reviews/pushes documentation only;
no new optimizer updates, collection or simulation. Read the top of
research_docs/TIGHT_TRAINING_DIAGNOSIS_20261116.md and the publication evidence index.
The completed run spans 13h38m58s; shared76 data and selected72 full pairs remain.
Original400, all valid76, experts, visual weights and necessary dependencies are protected.
Historical running/authorization snapshots below do not authorize automatic new runs.

## 2026-11-17 完成：固定56长训、三次DAgger、等更新对照与新20对测试

读SESSION_HANDOFF/集中诊断最新结论。01:50:52–15:29:50(+08)全部实际闭合，所有自有worker/25monitor退出。新test A3/20 B3/20，40合法、0软件中断、实际配对通过；前段持物120均12/20，首子目标均6/20，仍不稳定。最终按预登记八对开发选择共同72条完整A/B，76条候选退化但数据/模型保留。原400/当前76/专家/DINO/必要回退完整，源依赖1445存在；本session未删除，剩余28.49GiB。测试打开后无训练/选模，不自动重启。

固定56新增DP A4648/B4788、配套后端各6011更新；同波长训A0→1/8、B0→0/8，仅有限收益。等更新旧56/新65 A2→0/8、B0→2/8，不支持一致数据收益。三次新DAgger32机会20专家成功3679合法tick，学生前缀与过渡mask0；专家成功不计自主。最终20test已使用，后续仅回归。监控17.67秒间隔、RAM最低10.75GiB等限制如实保留，不称全程无缺口/旧50%资源保证。当前实验无需继续，后续工作需按用户新目标登记。

## 2026-11-17 当前：第三轮76条全流程闭合，最终配对开发运行中

round06 A DP29/1102、选19/722；B22/836、选18/684；两后端各18/2170，选A10/1207、B1/123。完整4对均0/4，持物120各2/4、0原生首子目标，较72条前段退化迹象；视频实际近孔失去支撑，两组各1fall/3timeout，0软件中断。原所有数据与模型保留。三次新DAgger累计20成功纠偏/3679合法专家tick，绝非20学生自主成功。

冻结运行树long03=235943b，final-development服务正串行执行训练闭合前登记的72/76八对同波比较，选整套共同数据快照，不混选数据量。之后执行20对新test，test打开后不再训练/选模。训练已结束，不另启轮次；仍须完成真实评估、科学审阅及推送，不能在后台启动处结束。原训练15:50:52/总17:50:52(+08)截止不变。

## 历史状态：round05已完成，第三轮后段接管待实测

最新真实状态以集中诊断报告及SESSION_HANDOFF开头为准。共同72条：A/B DP各18/648更新；后端A18/2071、B24/2760；完整4对均0/4，持物120两组4/4，原生首子目标A3/4 B2/4，0软件中断。两视频全解码/查看，近孔后失去支撑，尚无完整自主收益结论。原所有数据/模型保留。

下一轮采集专用post_subgoal已通过短检查、55项测试及既有numeric可达检查；尚未宣称专家能救回。拟用原family26–29、early/near/post_subgoal/post_subgoal八机会，当前完整72模型为源，先小规模实采审核后训练。原session训练15:50:52/总17:50:52(+08)截止不变，最终20新测试仍未打开；不得仅后台启动即宣布完成。

## 2026-11-17 — 固定56长训练闭合，首批开发A2/4、B0/4；正在扩展配对比较

两DP实际各192遍/5376更新：A从26/728完整恢复、新增4648、7039.59s，B从21/588恢复、新增4788、7142.87s；原始数据、mask、划分、归一化与采样不变。独立验证96–192窗口选择A97/2716（.005390522）、B99/2772（.005603639）；末尾验证A.005462025/B.005747975，后半程未持续改善，不能把实际完成预算当选中checkpoint更新数。两后端各刷新对应DP输入，实际64遍/6011更新，A1453.61s/B1462.59s；验证选A11/1036（.000295287）、B1/93（.000401766），warm-start旧匹配后端、fresh Adam已披露。

首批完整学生4对开发28820000–003全部合法、0软件中断，实际初态配对通过：A2/4完整插入（000为273tick、003为308tick），B0/4。A持物120tick4/4、原生首子目标3/4；B持物120tick2/4、首子目标1/4，两个跌落。A002首子目标后原生时钟重置，815tick超时，未延长或改成功判据。首对真实视频全部解码A273/B601帧并查看三视角关键帧：A完成抓取、搬运、转正、下插及释放；B搬近孔后姿态偏斜，约240–272tick失去支撑、物体落桌，后未恢复。不是专家救回结果。

这4对与历史基线不是同一执行波，不能单凭A1/4→2/4宣称因果收益。正在使用冻结dd82fc1将新A/B与原完整A/B基线放入同一8lane波、每波2个实际配对开发初态，目标8对后决策。新20对test仍未打开。midpoint owner/monitor正常结束；原冻结25bcc4a运行树未热改。evidence/tight_long_20261117/midpoint_development.json与midpoint_learning保存实际统计/曲线，视频在本地midpoint/development。尚未完成新DAgger、等更新诊断或最终测试。

## 2026-11-17 — 固定56条长训练：已登记，尚未产生新结果

新授权覆盖前轮停止条件；现场HEAD6031c12，无活动Tight任务，约77GiB磁盘/31GiB可用RAM/23GiB空闲VRAM。旧400、现56、原完整基线和所有负结果保留。先固定数据/划分/归一化/架构/采样/损失，后依据完整闭环再继续最多3轮分阶段DAgger；本session16h总界/14h训练界，不沿用旧截止。预留28823000–019共20对新测试，冻结最终模型前不打开，旧两批8test仅回归。

真实前端谱系（每行只计该模型选中祖先，不累加丢弃分支）：A初训选77/1155更新→37条选80/1520→49条选9/225→56条选23/644；B选80/1200→42/798→10/250→12/336。每次旧DAgger是EMA权重warm-start、fresh Adam/EMA，不是一个连续优化器。最近完整last A26/728、B21/588，均lr1.5e-5。原日志/metadata抽取在baseline_frontend_budget.json，含合法窗口目标曝光与实际末尾预算。epoch是完整轨迹遍历，B2每56条28次optimizer/EMA更新，非扩散噪声步/控制tick/DAgger轮次。

本次从上述last恢复raw model、Adam moments、EMA、global update、完整deck/采样曝光与RNG，仅显式重设有限学习率/平台计划：第一节点绝对192epoch（A新增4648/B4788更新）；若证据支持，第二节点360（相对原last新增9352/9492）。差140次来自原last不同，均相同终点5376/10080阶段update，不强称新增计算完全相等。第一节点lr3e-5、96epoch后24遍无实质改善降一次半，192前不以旧短平台停止。中节点只在96–192选模型，长节点264–360，避免把旧低预算best误称新候选。原best独立保留。

复用现有learn/train/bounded_extension入口：新root只读链接原numeric/视觉，复制可追加日志，模型用原子替换安全硬链接；恢复门限定数据/统计/采样完全相同，新增预算和源码身份显式注册。每候选DP之后重建后端计划，匹配旧完整后端权重warm-start、fresh Adam，64完整监督tick遍，不冒称跨输入变化的exact resume。16项聚焦测试通过（含长预算数据变更拒绝、checkpoint身份拒绝及不提前平台停止）。实际训练/自主收益尚未完成，后续持续补充。

## 2026-11-16 23:00 — 两轮分阶段DAgger和新独立测试完成，尚无自主收益

本轮已真实完成审计→4lane多阶段先导→正式共同纠偏→两轮DP/后端训练→每轮4对完整自主开发→冻结第二轮模型→新8对独立测试。运行20:48至22:58，约2h9m21s；没有沿用旧15:30截止、改变10cm布局/网络/控制/物理/成功判据。全部自有worker/monitor退出；保留两个准备阶段故障服务及原回执，不把failed服务误报为活动训练。新测试已打开，此后不按其结果追加训练、选模型或重复试验。

新增24合法采集机会中19次真实接管、19次专家完整救回，5次未达条件保留为未接管机会；2873有效专家tick。两轮共同train37→49→56，始终validation6，旧数据累计。最终26条混合轨迹/4019合法专家tick（含原7条）在A/B当前缓存中全量审计：完整time/robot/control_segment/mask与原始numeric一致，后端target只取合法专家最终命令；DP窗口mask排除所有无标签prefix。原始控制源、真实q_after和u_expert时序的逐轨准入检查通过。学生前缀和2tick控制队列过渡mask0，但完整历史继续作为专家后缀输入；没有学生自监督。phase_audit.py新增--all-corrections仅扩展只读审计范围。

round02：A DP18遍450更新/选9，B20遍500更新/选10；后端各24遍2129更新，A选24/B21。round03：A DP26遍728更新/选23，B21遍588更新/选12；后端A21遍1973更新平台停止/选11，B24遍2254更新/选21。两组同数据/划分/40DP与24后端上限/平台规则；实际更新量不同，不强称等计算量。每轮更新各自DP后均重建后端输入。round03最佳独立验证A DP .00550676/rear .000289578，B .00580506/.000365917，仅各标签空间内解释。

自主开发：原37条A1/4 B0/4；round02 A0/4 B1/4；round03 A1/4 B0/4（A28820003,272tick完整成功）。round03两组近孔筛选均2/4、对准筛选均1/4，持物120tick均1/4；A较round02近孔4/4、持物120tick4/4退步。真实表现不稳定，不能称失败整体后移。首对开发视频各601帧全解码及关键时刻浏览：A未稳定抓起；B近孔转正后约300tick失去支撑。保留前段纠偏数据并未保证前段能力不退化。

最终新测试28821000–007：A0/8、B0/8，16合法、0非法、0rollout软件中断，两波实际可观测初态配对通过，隐藏PhysX/随机流不称精确相同。A/B各1跌落7超时；首子目标A0/8 B1/8。B28821001首子目标后原生时钟重置，897总tick超时，未修改超时。诊断近孔筛选A/B均5/8，对准筛选A1/8 B3/8，持物60tick均5/8、120tick A3/8 B5/8；筛选不是原生成功。首对新测试视频各601帧全解码、查看真实三视角：A抓起搬近孔、转正后未插入，约360–420tick倾斜失去支撑；B未稳抓、物体留桌，后续手部运动没有恢复。近孔误差、姿态和接触丢失时刻在final_part0/1逐轨记录。

两次非物理故障均有界恢复：formal02误用默认2CPU导致16线程执行后端准备拒绝，改用原已验收RESEARCH_CPUS=8-23；round03评估准入漏认phase平台停止配置，补充严格识别后在eval_recovery01只评估原模型，0新增优化/0重复物理起点，10项准入正反测试通过。最终四模型SHA重新核验通过。原400manifest SHA不变且全部文件存在/大小匹配，现有1425个manifest源依赖无缺失；剩余77.20GiB。本轮没有再删派生产物；此前126.03GiB清理证据保留。八个实际GPU阶段监控missing0、最大采样间隔1.94s，采样最低可用RAM20.44GiB、峰值GPU已用12519MiB；这是采样证据而非连续硬保证。

结论：分阶段触发确实取得后段真实可救状态，专家19/19能救回；离线误差下降未转化为独立学生自主插入收益。旧8test仅历史回归，本轮使用另8个预登记未参与采集/模型选择的test；两个0/8群体不同，不构成严格配对前后效果估计。10cm布局减少物体—基座初始几何干扰、专家仍可完成全任务的前轮结论保留；没有新增布局因果证据。当前结果不支持继续盲目增加同类示范或延长训练，应保留本轮负结果与前段退化证据。

证据：research_docs/evidence/tight_phase_20261116/{summary,collection_summary,round03_supervision,final_supervision,round03_development,final_test,final_part0,final_part1,final_audit}.json；两轮learning.json与validation.png在对应round02_learning/round03_learning。完整本地视频位于outputs/visuotactile/run/tight_phase_20261116_01/round03/eval_recovery01/development及final_test/part0。代码/MD/小报告推送origin/feature/tight-state-foundation，大模型/原轨/视频不入仓库。

## 2026-11-16 22:47 — 第二轮模型训练闭合，修复评估准入漏项后恢复

round03 DP A26遍728更新/B21遍588更新，后端A21遍1973更新平台停止、B24遍2254更新达到上限；没有新自主结果。新增7纠偏1172有效专家tick，两组numeric/后端完整time/robot/mask/segment及最终专家target一致，窗口mask排除prefix；旧12条已单独审计。总24合法机会、19真实接管全救回、2873有效tick；collection_summary.json给出分阶段分母和初态family覆盖。

原学习owner于22:43:27回收，monitor0；evaluation_prepare在任何仿真前拒绝A，原因completed_pair仅认识旧预算而遗漏已注册phase_dagger_budget_v1的合法平台停止。tools/tight_fresh_rollouts.py补充严格该后端profile，不降低minimum/stop/hash门；tests/test_fresh_rollouts.py十项通过。learn.py增加唯一evaluation_only_recovery：原failure/owner与未创建development检查、原模型只读链接及hash核对、新监控root、原截止不变、0新增优化/0重复物理机会。原训练失败回执保留，不覆盖。将使用独立eval_recovery01完成原4对开发后再冻结新8对测试。

## 2026-11-16 21:52 — 第二批新增7条纠偏，共同56条继续训练

formal02_recovery01八合法机会、七真实接管全专家救回、1172有效tick；A支撑变弱条件未到达，完整601timeout，未入池。对准接管A211/B286tick，专家分别再执行234/72tick完成原生任务；近孔139/155、支撑变弱B153、早期66/64。控制相位7/10/7/11/9/6/4，真实控制/标签与prefix mask审计通过。八lane循环/准入总335.45s，7成功纠偏约75.12/h，仅本批测量，不泛化为持续吞吐。

采集owner/monitor21:50:23正常退出，round03继承完整49旧轨迹、合入7新轨迹，共同train56/validation6/test0；A/B各自当前完整模型继续，更新DP→重新生成各自后端输入→Transformer→4对自主。新阶段累计24合法机会、19专家救回/2873有效tick，五未触发不算救回失败；所有prefix仅作实际历史。当前缓存运行，第二次学习未完成，新盲测未打开。

## 2026-11-16 21:46 — 首次新阶段全闭环完成，继续第二次迭代

round02共同train49/validation6完成。A DP18遍450更新、验证选9；B20遍500更新、选10，均平台停；两后端24遍2129更新，A选24/B21。独立验证最佳A DP .00574271、rear .000301408；B DP .00581108、rear .000406490，各标签空间内部解释。两组缓存逐time/robot/mask/segment/最终命令检查通过，新增12纠偏1701有效专家tick全部保留真实prefix，不监督学生动作。

8次自主开发全部合法、0软件中断，实际配对通过：A0/4、B1/4（28820003,282tick）。A3fall/1timeout，B其余3timeout；首子目标各1/4。A持物120tick4/4、近孔触发4/4、对准筛选3/4，B2/4、2/4、2/4。上轮A1/4、B0/4，因此不是一致收益，更不能声称失败整体后移。A/B首对三视角视频全解码480/601帧并查看关键时刻：A抓起、搬近孔并转正，持续调整后约360tick失去接触，后跌落；B早期抓持未稳定，物体倾倒在基座/桌上，手继续动作但未恢复。B一次真实原生完整成功仅属开发结果。

round02 owner/monitor于21:42:29正常退出。根据真实失败选择训练family12–15×两组，四条件alignment/near/weakening/early，各一family，formal02_recovery01实际启动；成功后缀至少2条才聚合累计全部49旧数据并进入round03同预算完整学习/开发。第二次学习之后冻结并一次打开独立28821000–007，不依据新test再调参。当前没有新自主结果。

首次formal02准备误用run_cpu默认2CPU affinity，而原验收Kit16线程需要16CPU可见，准备阶段拒绝、0仿真机会；随后服务因prepared缺失退出。保留原formal02及日志，停止仅等待该失败root的自有round03服务。唯一恢复用RESEARCH_CPUS=8-23、torch/BLAS仍2线程，与原验收设置一致，新root/服务，不改变物理、seed、截止或重复执行。冻结phase03 d66755b，无活动热改。

## 2026-11-16 21:05 — 新阶段首轮共同49条训练已接续

formal01八合法机会闭合，A3/B2成功专家纠偏、827有效tick；另外三次未触发接管而原生超时，不作为专家救回失败。两次对准接管A182/B195，支撑变弱A132，早期A61/B59；没有固定规划边界取整。与两先导合计16合法、12真实接管全部救回、1701有效专家tick，四次未达条件未入池。已审核控制权/mask/真实q_after及target标签，学生prefix和2tick过渡保持mask0。

formal01于21:03:49 owner/monitor正常退出，round02随后从冻结phase02树启动共同train49/validation6/test0；原37条全部累计，未改变归一化原train30、采样权重和标签语义。当前缓存阶段，不提前宣称训练完成或自主收益。后续同规则最多40DP/24后端遍，先更新两DP、刷新各自后端输入，再训两Transformer与同4对开发。

本批453.51s含准入/启动后执行，实际循环421.07s/3269有效lane-tick，7.76tick/s、lane利用67.99%；环境含渲染163.82s、控制器107.16s、完成审计105.22s、提交22.66s。八lane本批不构成严格加速证据；保持已验收共享视觉、同帧render复用、512MiB有界writer与2验证进程，不采用未过门的历史裁剪。报告evidence/tight_phase_20261116/formal01.json保存逐起点、监督、触发和计时。

readout.py增加显式--root只读查看新轮回执，禁止与--save组合覆盖旧进度；实际只读调用和py_compile通过。活动冻结源码未热改，旧holdout仅回归，新28821000–007仍未打开。

## 2026-11-16 20:57 — 四类小规模触发验收与新盲测隔离

pilot02四合法全部专家完整救回：搬运A99/B98、近孔A159/B152tick；557合法专家tick。两个先导合计8合法、7成功纠偏/874有效tick，0软件中断。搬运仍接近原早期窗口，不将其称为后段新覆盖；新增价值主要在近孔、对准及近孔支撑变弱。正式formal01四family×A/B共8机会已串行开始，分配对准2family、支撑变弱1family、早期接触1family，保持共同数据和一致执行约束。

普通服务只在formal01完全闭合且owner回收后聚合pilot01/pilot02/formal01审核通过的后缀，继承全部37旧合法轨迹，再串行A/B DP→刷新各自后端→Transformer→配对开发；最多40/24epoch、至少16/12后按验证平台停，两组相同规则。不把开始或专家成功写成学生收益。

final_test准备入口新增显式预登记文件参数：本轮28821000–007与原测试/开发/训练/验证隔离，登记时间必须早于最终训练完成；冻结前不打开，默认旧实验路径保持复现。final_report允许登记的实际资源roots，避免错误读取旧实验监控。当前仍未运行新测试。

## 2026-11-16 20:54 — 首批四环境后段接管验证已闭合

pilot01四机会全合法、0软件中断：对准组B在200tick接管并救回，A未达到注册对准条件而601超时、没有强行固定tick接管；支撑变弱组A183/B133tick接管均成功。共3条成功专家后缀/317有效tick，phase5/3/8，全部学生prefix和队列过渡屏蔽，原始控制/标签与因果触发回放审计通过。两服务串行交接，pilot01 monitor0/owned退出后pilot02才启动，后者当前检验搬运与近孔，尚无完整结果。

实际pilot01循环194.92s/1440有效lane-tick（7.39/s），controller69.08s、env74.04s、finish audit29.60s；四lane尾部利用率59.90%。原八lane队列244.93s/2612（10.66/s），不同轨迹故非严格速度对照。后续优先同源既有8lane批次减少启动/低利用尾部，保留512MiB有界writer和两验证进程。检查旧exact-tail门发现历史完整记忆数值验收失败，未采用该优化。冻结视觉只复用相同输入的基础编码；各轮重新计算可训练历史与后端计划。

新增phase_report.py记录每类student-prefix可达、真实接管/救回、合法mask、有效tick、相位、孔口误差、失去接触及计时；phase_pool.py只合并审核闭合的同一pair采集manifest并链接原轨，不重跑、不覆盖失败。两者尚未用于新训练完成声明。

## 2026-11-16 新阶段DAgger：正在审计与小规模接管验证

最新授权继续10cm布局完整A/B共享DAgger，覆盖旧停止条款；不改变网络、物理、控制或原生成功。新session tight_phase_20261116_01独立6小时总界/5小时训练界，最多两轮完整学习、8个先导及最多32个额外纠偏机会，软件故障每阶段最多一次新身份恢复。首批4lane实际并行验收，之后按吞吐与资源决定；不热改运行源码。旧8test仅回归，新28821000–007保留到最终模型冻结后一次使用。

已真实审计原37训练：7纠偏/1146合法专家tick，两组numeric与原始控制/标签一致，学生前缀与队列过渡mask0；两组后端缓存完整time/robot/mask/segment与原轨相等，命令目标一致，DP窗口mask排除所有无标签tick。完整历史不截断、不将prefix冒充监督。新多阶段触发只读已完成实际transition的特权几何/接触，安排下一动作接管、不按mod12取整；尚未实测救回，不宣称有效。主要按搬运平移、近孔root、孔口keypoint误差和近孔支撑变弱筛选，保留已有早期纠偏能力。原生mask/队列/执行器不改。现有源监督审计与回放证据在evidence/tight_phase_20261116。

## 2026-11-16 20:14 — 新布局完整实验结束：干扰减轻，专家36/36，独立学生测试均0/8

实际清理、原位/5cm/10cm专家试摆、新示范、A/B随机初始化训练、完整共享DAgger一轮及最终独立测试全部完成；三个学习/纠偏/测试服务inactive/MainPID0，无本轮worker遗留。最终测试于20:10:59闭合，20:11:00 owner回收子进程、monitor以0退出。最终测试已打开，不自动续训、添轮、调参或重复测试；旧15:30截止未沿用。以下旧条目中“正在运行/测试未打开”是历史快照。

选定仅插销起点XY平移10cm，位移(-93.401,+35.725)mm，孔位/资产/物理/120-60-5Hz/完整成功判据不改。原位3/3成功；5cm两合法均成功、一保守碰撞门拒绝；10cm三合法均成功。自然沉降后原位两例物体—基座表面间距约0.009/0.044mm且高度受基座影响，10cm三例15.45–18.23mm、无明显竖向位移；新36条沉降间距14.87–24.05mm。支持减轻真实物体—基座几何接触干扰，不等于证明手指碰撞力或视觉遮挡的独立因果改善。专家新train30/validation6全部合法、36/36原生完整成功，没有替换seed；两次物理启动前软件错误与pilot退出卡顿另存。

两学生从随机DP/Transformer开始，共同train30/validation6；初训各前端80遍、后端40遍，独立开发均0/4。一轮完整学生纠偏8合法机会，A3/B4共7条真实成功专家后缀、1146有效tick合并同一冻结train37池，学生前缀和2tick过渡mask0；各自DP更新后刷新后端输入再训Transformer。两组相同40–80遍/平台停止规则，A前端80遍、B51遍停，后端均40遍，实际更新量不强称相等。开发A1/4、B0/4；此后冻结模型，预留8对test各跑一次。

最终独立原生完整插入A0/8、B0/8，16合法、0非法、0软件中断；两波实际初态配对均通过，隐藏物理状态不称精确重放。A一跌落/七超时，B两跌落/六超时；首子目标A1/8、B2/8不算完整成功。B seed28819001首子目标后原生时钟重置，806tick超时，不是延长原超时。首对真实三视角视频各601帧全部解码并浏览关键时刻：A抓起转正并搬近孔，随后倾斜、撤手后在基座/桌面旁失去支撑；B近孔持续调整但未完成对准，后倾倒到桌面，均601tick超时。开发的一次成功没有形成独立测试改善证据；没有同训练剂量旧布局对照，不能将变化单独归因于拉开距离。

清理净释放135318011904bytes（126.03GiB）：256份闭合失败RGB-D，保留全部数值/控制/结果及36份完整代表失败，未将学生失败叫数据损坏。最终审计400保护数据文件存在且大小匹配、manifest SHA与10月31日保护一致；现有1406个manifest依赖均存在，最终四个模型重新验SHA通过。没有再删活动文件/有效源/专家/预训练权重。当前剩余约103.76GiB。最终测试采样最低可用RAM20.85GiB，峰值GPU已用12271MiB；本轮按已授权全GPU、6GiB/12GiB准入门执行。初训最大采样间隔9.70s，后续最大1.58s；missing计数0不代表连续硬保证，保留全部原始监控。

只读final_report.py在生成统计前核对闭合/无worker错误、每个test seed恰好A/B各一次、实际配对通过、最终模型hash；真实报告执行及py_compile通过。最终证据：evidence/tight_layout_20261116/final_test.json、final_audit.json，前期清理/试摆/采集/学习/纠偏证据同目录。代码与小报告推送origin/feature/tight-state-foundation；大数据/模型/视频留本地。

## 2026-11-16 20:01 — 首轮共享DAgger完整闭合，A开发1/4，最终测试已冻结启动

真实采集→共同37train/6validation→A/B DP→各自新DP后端输入→Transformer→8次完整自主→owner/monitor退出全部完成，0软件中断。A前端80epoch/1520更新，选80；B51epoch/969更新、验证平台停，选42/798。两组相同40–80/平台规则，不是强行等epoch；A46末/B43末LR减半。两后端40遍/3200更新，A选39/3122，B选40/3200；A34末LR减半。原验证空间不变，前端最佳误差A .00695559→.00582831、B .00701769→.00586132，后端 .000404844→.000324505、.000585439→.000475277。仅各组内部比较，不以跨标签loss排名。

同四对开发初态全部合法，A1/4原生完整插入（seed28820001，331tick），B0/4；初训均0/4。A对准/首子目标2/4，B1/4；持物120tick A4/4、B2/4只作诊断。A000完成首子目标后滑落、820tick原生超时，B001为819tick原生超时；任务子目标会重置原生时钟，不是改变601超时。其余A一601超时/一399跌落，B两601超时/一411跌落。首对真实三视角视频已浏览，A转正并到孔后撤手但未完成，B早期抓取支撑丢失；不把A首子目标当完整成功。可观测配对通过，隐藏状态不声称精确相同。

source=dagger01/learning，本轮到此冻结；最终8个预登记独立test seed28819000–007各A/B一次，分两波8lane，tight_layout10_20261116_final_test01，冻结99cfaf7/service tight-layout10-final-test01-20261116。测试正在运行，尚无结果；此后不据test调参/选择/续训。A的1/4是小样本开发改善，不证明布局单独的因果效应，也不证明稳定泛化。旧布局没有匹配新数据/训练剂量的同轮对照。

## 2026-11-16 18:58 — 首轮新布局纠偏采集闭合，共同37条已开始更新

8机会全部合法、0软件中断；A3/4专家救回，B4/4。A seed28817002未形成contact-height窗口，完整自主601步超时，未执行fixed fallback、未入池。七次真实接管在96–128tick，共1146有效专家动作；每条前缀mask0，2tick队列过渡mask0。实际numeric逐数组验证q_reached等于同transition真实q_after，u_expert等于实际执行target；没有把学生动作当专家标签。成功恢复不是自主插入。

共同冻结train37/validation6/test0，仍原train30统计、每条权重1。采集monitor0退出后学习owner启动，A DP已完成首epoch19更新；B后续相同规则。原24h/22h截止、完整学生与原生成功不改。新只读correction_report.py与evidence/tight_layout_20261116/dagger01_collection.json保留全部分母、触发与标签审计；运行worker冻结99cfaf7未热改。

## 2026-11-16 18:51 — 新布局初训与完整自主完成，共享DAgger已接续

共同train30/validation6，学生随机初始化；A/B前端各80epoch/1200更新，独立验证选A77/B80；后端各40遍/3080更新，选A40/B39。均达到登记预算上限，不声称完全收敛。前端监督空间不同，不能比较A/B loss大小判断优劣。真实曲线与逐初态行为见evidence/tight_layout_20261116/initial_learning。

四对独立开发初态全部合法，A0/4、B0/4原生完整插入，0软件中断、0对准/首子目标；各1次原生跌落，其余各3次601步超时。持物60/120tick诊断A2/4、B3/4，不替代完整任务结果。首对实际三视角视频已查看：两组抓起、搬近基座并转正，插入端未完成对准后滑落；其他初态还存在抓取失败。暂未证明新布局提高学生自主插入。

四对首动作前q/qdot/目标完全一致，位姿/速度在1e-5容差内；不是隐藏状态精确重放。learning01于18:51:33完成，18:51:34 owner/monitor退出，monitor0；此前评估监控提前退出未在这8次复现。

已基于失败阶段选择一次接触抬升后的纠偏：tight_layout10_20261116_dagger01，冻结99cfaf7，服务tight-layout10-dagger01-20261116；原train前4family×完整A/B共8机会、contact_height触发，无fixed fallback。现在仅采集运行；成功实际专家后缀合并同一冻结池、前缀mask0，DP更新→重新生成后端输入→两Transformer→同4对完整开发评估。保持原24h总界/22h训练界，统计仍原train30，采样权重1，两组预算同规则。尚无新纠偏/训练/自主结果，最终独立8对test未打开。

## 2026-11-16 新布局36条示范完成，随机初始化训练已接续

10cm布局独立train30/validation6已全部闭合：36机会、36合法、36原生完整成功，0任务失败、0替换seed。此前两个启动前软件问题另存原root，不并入物理机会；原pilot关闭卡顿也保留。36份实际初始可观测状态哈希互异。新示范抓前24/36/48tick的碰撞盒基座表面净空14.87–24.05mm；这是实测物体—基座几何，不是手指—基座力归因。专家仍可完成抓取、搬运、对准与插入。

采集owner与monitor已退出，退出码0；数据字段与训练标签审计通过。冻结8bb8e23、隔离树layout_pipeline02已自动接续共同train30/validation6，A优先，DP与Transformer从随机权重开始；尚无新学生自主结果。维持预登记40–80遍前端/20–40遍后端独立验证停滞规则、原总截止、相同A/B预算。没有重启旧15:30任务或混入旧布局数据。

`scripts/tight_layout_20261116/collection_report.py`重算闭合numeric的实际几何并绑定已审计数据manifest。首次汇总误读capture内不存在的sha256字段，改为读取已审计manifest的source_sha256并核对真实路径；不改原始数据或运行worker。报告[collection_complete.json](research_docs/evidence/tight_layout_20261116/collection_complete.json)记录全部36机会。

## 2026-11-16 当前：仅平移插销起点的布局假设验证

当前授权覆盖此前禁止新采集/训练与已结束15:30截止：先实际清理，原位/远离基座5cm/10cm小规模专家全任务比较；可用后新版本约30独立成功示范，A/B共同划分、DP与Transformer随机初始化，再完整DAgger共同冻结池。原孔位/资产/物理/120-60-5Hz/任务成功不改，不大改模型/采样/控制。A=q[t+1]+原几何，B=u_expert，后端均最终专家命令；学生前缀只是真实历史。

现场在continuous_vision_20261114，HEAD e6d48db与origin/feature/tight-state-foundation一致；narrow_followup同名本地分支落后且脏，保留。16:46无活动研究worker；旧可靠评估16次均合法、四组各0/4原生插入已结束。

新root tight_layout_20261116_01。已先登记并执行256份闭合失败RGB-D退休，保留数值/控制/结果/已有视频和36份完整代表失败，所有成功及1363个manifest源保护；净释放135318011904bytes。不是损坏数据删除，不重算旧清理。清单/逐文件SHA在root/cleanup。

新pilot登记3初态×3布局，共9机会、原有慢速专家/真实观察/原生完整成功；独立2h只界定pilot。位移只改native fixed_start_pose XY，孔位按原相同seed生成后冻结；超旧object采样框是明确新初始化，不裁剪。每初态保持z/旋转/关节/孔/事件seed，隐藏状态不称精确配对。真实碰撞盒表面距离与合法性、首组3视频后审查；偏移布局至少2/3原生全任务成功且合法、可见、支撑通过才进入重采，允许有依据的一次小调整。尚未启动/无新结果，不把准备写成有效。

## 2026-11-16 当前完成：可靠的既有完整策略→完整任务评估

最新用户要求接续8b946ca，只完成最小配对/协调/监控修复及既有四模型完整评估，不扩大采集、模型组或重构，不继承已结束15:30截止。任务已于16:05完成：tight_reliable_eval_20261116_01，4开发初态×A长/B短/A11/B15，16合法完整执行、0软件中断，四组原生成功均0/4。真实初态通过配对，四阶段交接和完成后零worker续接通过，所有拥有进程已退出。保留A11/B15及A14+rear22/B23+rear6，原2成功纠偏/全部断点/缓存不删；本轮未续训独立验证退化的候选。阅读集中诊断报告开头和最新handoff，不自动重启旧15:30任务、DAgger或新训练。

## 2026-11-16 当前任务：延长训练后的持物稳定性诊断

接续3bcccc0；保留A长训候选、B长DP+短后端及A11/B15安全回退。
不启动20轮DAgger，不改采样配比。先复用既有轨迹定位A真实失稳与正常任务
变化，比较相同真实输入下短/长后端；再登记少量新开发family作完整学生验证。
可有证据地有限延长一组训练，不按best出现较晚直接认定未收敛或采用候选。
新诊断身份tight_stability_20261116_01，有界3小时，原budget任务已完成且不重启。
所有原记录/模型保留，输入捕获为只读诊断，绝不成为额外控制或训练标签。

## 2026-11-16 前次任务：固定分布延长训练诊断（已完成）

最新用户要求暂停新增DAgger与采样配比修改。复用19末尾完整DP状态，固定348train/6validation、A11/B15初始化、latest_repeat12、B2和既有监督/执行语义，最多24epochs；独立验证连续4次不足0.5%改善时减半LR，减后仍停滞且至少16epochs则停止。DP后刷新对应后端输入，再以相同A11/B15后端初始化和种子做8至24的同序列对照；保留best及8轮best，不把只加载权重称严格续训。用户授权有界真实训练、短闭环、必要清理与原分支推送；不启动DAgger循环。具体登记在scripts/tight_budget_20261116及集中诊断报告。

## 2026-11-16 夜间最新要求：先诊断，两个真实闭环后才允许脱离监督

用户最新消息要求先完成已入库26条训练，追踪真实标签/曝光/接管时机，用固定训练家族诊断学习瓶颈。不得无限堆数据或把专家恢复当自主成功。主Agent必须监督两个连续完整采集→准入→DP→刷新输入→Transformer→自主评估小循环与交接，才能释放无人值守屏障。

原04的02:05:20截止来自自行登记的六小时临时时段（scripts/tight_fresh_20261115_04/launch_config.json hours=6），不是外部机器配额。用户本次明确允许延长到次日上午；原04/13现场和截止不改，待其阶段闭合后另建截至11月16日09:00 +08的新有限session。当前只准备，不能把两循环或后台可靠性写成已通过。

## 2026-11-15 22:25 采集吞吐优先，旧训练保留

用户最新要求已将正式采集吞吐列为工程优先级。04训练保持冻结；未启动的05边界launcher已停止并保留priority_superseded.json，不启动旧的大量完整评估安排。新增GPU观察/历史/控制合批、批量CPU快照、向量专家队列映射、独立lane补任务、空闲标准相机停更、固定外参缓存及抓持阶段评估入口。实际队列/相机验收与正式加速尚待；当前不是成功或提速结论。

11项短检查通过，正式FP32下真实A11权重/记录输入配冻结patch fixture的最大目标差5.18e-7rad；初次CUDA检查遗漏正式precision设置的失败已说明，没有放宽最终2e-5rad检查。旧路径4机会真实早期纠偏对照已启动于04/throughput_baseline15_01，来源A11/B09；新队列将用同负载比较。全部保留04固定02:05:20截止。详情见scripts/tight_fresh_throughput_20261115/README.md与对应证据目录。

## 2026-11-15 21:20 最新优先级：先练稳接近、抓起与持续持物

用户要求在真实早期偏差时接管，优先重访早失败训练family；不能主要等待held入口或用fixed1补充示范代替纠偏。来源按抓持证据选择A11/B09，两个网络分别记录新早期后缀曝光与拟合；仍DP→刷新计划/特征→独立后端→完整自主。90%以上持物目标需要固定及额外隔离开发初态支持，原test22保持隔离；本轮未达标，不自动转后段。第十四轮冻结训练继续，第十五批新源码在旧owner正常退出后衔接，继承04固定02:05截止，不能重置。详见scripts/tight_fresh_20261115_05与最新handoff。

# Tight-Insertion：2026-11-14 当前授权与工作合同

本文件替代此前叠加的任务说明。历史授权及证据保留在 Git 506d185 和研究结果文档，旧run的截止/预算不延续到新任务，也不重启那些run。

## 2026-11-15 新增执行要求

最新用户要求：减少繁琐重复检查。每次实现变化采用统一短检查入口，复用未变化的已有证据，通过后推进真实采集、训练和自主执行，不扩展无关检查矩阵。

前端训练采用显式新版本：从所有合法动作时刻随机抽规划起点，完整真实历史每visit重算一次；部署与后端计划仍commit12/5Hz。A的手物几何监督需要轮换、明显增加样本并记录不同构型覆盖；先少量真实更新测耗时和梯度，再决定半采样或较小轮换批次。保持平均损失、实际optimizer/EMA更新次数和独立验证，不把增batch后减少更新算作等量训练。

持续扩大窄域有效成功纠偏并完成真实采集→前端→缓存→后端→完整自主。约5分钟50条是待争取的工程目标，不是已实现或放宽质量的理由。必要短检查后推进，复用未变化证据。用户允许主Agent观察完整一轮及下一轮交接正常之后，由有界普通脚本在后台继续；必须先验证交接与清晰阶段/失败记录，提交实际代码、脚本和小报告。旧session截止与现场不改，新session独立登记。

## 本轮目标

2026-11-14接续补充授权：朝100–300条有效新增轨迹推进，可增加新的训练初态、完整专家和真实纠偏，验证family保持独立。按证据修改网络、监督、动作表示和采样，允许简单完整学生诊断。必须把可扩展多环境、批量视觉/网络与必要I/O优化接入真实采集→训练→自主评估；8/16/32/64/128及更高由实测有效吞吐和资源决定，没有四环境上限。允许显式版本化的TiledCamera/GPU物理/线程后端验收，保留资产、120/60/5Hz、29D目标及任务成功语义；不同后端不要求逐位轨迹相等。当前域只有毫米级初态变化、未启用质量随机化、摩擦倍数固定，不能宣称广泛物理泛化。

从约30条完整、自然成功、不同初态且动作顺序一致的示范重新训练两个完整学生：A预测实际q_reached，配几何与后端；B预测专家绝对目标命令，配同类后端。DP和后端随机初始化，通用视觉预训练可复用。后续真实DAgger纠偏不受30条限制。采集/训练/损失/采样/网络/历史/接管/性能优化按证据决定，用户已授权直接实施及推送。

## 不变的实验语义

- 保留已确认资产、原生物理/PD/任务成功标准，120Hz物理、60Hz控制、5Hz DP规划，最终29维绝对关节目标rad。不得通过改变判据、重置或物理来改善结果。
- A的q_reached[t]明确是transition t结束的q[t+1]（1/60秒后），不是最终稳定构型。B与后端监督u_expert[t]是该transition实际专家执行的目标，不是后态位置。当前未来标签不进学生条件。
- 每个控制tick的真实三视角RGB-D必须进入学生视觉处理及持续历史，后端读取本tick更新后的视觉；不能以每12tick采样或重复旧特征冒充60Hz输入。DP去噪仍只每12tick。
- 学生前缀留作真实历史，不伪造专家标签。接管后重新观察真实演化，不拼接旧失败后段。队列过渡/标签mask与真实执行对齐。前端更新后刷新后端所依赖计划和可训练特征；仅严格同源的冻结视觉特征可复用。
- 每个环境独立episode/时钟/记忆/reset；子目标不是episode reset。可见初态相等或seed相等不意味着PhysX隐藏状态精确重放。
- 训练统计仅用本轮训练示范；整初态family划分，独立验证/开发，旧test22保持隔离。报告各阶段拿起、拿稳、转正、对孔、插入及完整自主结果，专家救回不算学生成功。

## 自主执行与资源

- 整张GPU可用于研究，不沿用旧50%利用率上限。保留内存/显存/磁盘安全余量，保护无关进程，不做全局驱动/系统更改。
- 主Agent持续分析阶段结果、故障和下一步；普通脚本负责持久作业/事件记录。启动后返回不等于完成监督，禁止用固定脚本假称科研判断。
- 已登记run的截止和现场保持原样。完整阶段审查后，主Agent可按本轮持续研究授权建立独立的新session，记录来源pair、数据、旧截止和新阶段预算；无需为已授权的常规衔接重新询问。新session不是旧run续期，未完成机会不得静默重跑。
- 旧学生权重及失效衍生缓存可按依赖清理；成功专家、原始示范、通用视觉预训练与必要原结果不可删除。删除有清单与真实释放字节。
- 已运行代码固定source commit/源码hash，不热改活动worker。失败现场保留，修复采用新attempt身份，禁止静默覆盖结果或重复计数。
- 公共修改审查并测试后，只推origin/feature/tight-state-foundation，禁止force/upstream。大数据/权重/视频留本机。每次实质变更同步CHANGELOG、合同及实际结果。

## 当前入口

先读research_docs/USER_RESEARCH_DIRECTION.md与research_docs/README.md，再读CONTRACTS、PERCEPTION、DAGGER_METHOD和SESSION_HANDOFF最新条目。本轮隔离树bc+rl_RSS_continuous_vision_20261114从远端506d185建立；开始时GPU无研究worker，旧工作树脏文件保留。未完成验收、训练与真实闭环前，不能宣称路线有效或问题已全部解决。
