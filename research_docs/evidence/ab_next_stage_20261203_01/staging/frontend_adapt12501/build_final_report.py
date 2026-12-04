"""Render the completed current round from authoritative audits; never dispatch work."""
import csv
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

PROJECT = Path('/home/CNS2025331827/docs/bc+rl_RSS')
ROOT = PROJECT/'outputs/visuotactile/run/ab_next_stage_20261203_01'
E = 'evidence/ab_next_stage_20261203_01/'
def read(path):
    return json.loads((ROOT/path).read_text())
def link(name, path):
    return f'[{name}]({E}{path})'
def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])+'\n\n'
def stamp(value):
    return datetime.fromtimestamp(value,ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d %H:%M:%S')

train=read('frontend_adapt12501_local_training_complete.json')
eval=read('frontend_adapt12501_local_audit_v1/summary.json')
fit=read('frontend_adapt12501_trained_fit_cpu.json')
geom=read('frontend_adapt12501_local_online_geometry_audit.json')
stop=read('frontend_adapt12501_stop_after_round.json')
assert train['complete'] and train['all_learning_owners_reaped']
assert eval['complete'] and eval['all_attempts_reaped'] and not eval['final_test_opened']
assert fit['complete'] and stop['forbid_followup_training'] and stop['status']=='stopped_after_current_round'
assert read('frontend_adapt12501_process_closure.json')['all_owned_processes_gone']
summaries={r['role']:r for r in eval['summaries']}
parts=[]
def para(text): parts.append(text+'\n\n')
para('# A/B 本轮训练与完整自主结果报告 — 2026-12-04')
para('本报告对应 `frontend_adapt12501`：同一 125 条训练历史上的原前端适配、匹配缓存重建、局部后端学习，以及 A/B 各 16 个完整自主开发机会。依用户最后指令，本轮完成后停止；不接续新的训练、采集、在线 PPO、新基线或封存最终评估。此前已闭合实验保留在[全阶段报告](AB_NEXT_STAGE_20261203.md)与'+link('逐组开发矩阵 v9','development_matrix_v9.md')+'。')
a,b=summaries['A'],summaries['B']
para(f"本轮严格完整自主结果为 **A {a['confirmed_success']}/16（{100*a['confirmed_success']/16:.2f}%）、B {b['confirmed_success']}/16（{100*b['confirmed_success']/16:.2f}%）**。分母包括全部登记机会，非法初态与技术未知另列；阶段通过不算完整成功。这些是反复使用过的开发初态，不是独立终测，不能据此估计泛化成功率。80–90% 研究目标没有实现，未晋升或覆盖原正式 A/B。")
parts.append(table(['角色','旧开发 8','较新开发 8（已打开）','全部机会','合法完整','非法初态','技术未知'],[
    [role]+[f"{next(x for x in eval['cohorts'] if x['role']==role and x['cohort']==c)['confirmed_success']}/8" for c in ['old8','fresh8']]+[f"{summaries[role]['confirmed_success']}/16",summaries[role]['legal_complete'],summaries[role]['illegal'],summaries[role]['technical_unknown']] for role in 'AB']))
para('任务为 Play2Perfect / Tight-Insertion 的 KUKA + SHARPA 抓取、搬运、对准、紧配合插入，在原 Isaac Sim/PhysX 执行环境内完成全回合。没有在硬件机器人上作性能验证。权威工作区为 `/home/CNS2025331827/docs/bc+rl_RSS`，发布分支为 `origin/feature/tight-state-foundation`，目标仓库为 [mao455/bcrl_visualTactile](https://github.com/mao455/bcrl_visualTactile/tree/feature/tight-state-foundation)。')
para('前期已完成的关键对照如下，仅用于交代本轮 A H24/K6、B H12/K3 的来源。下面每行旧开发组均为同一批反复打开的 8 个初态，不能跨行合并成功数，也不能将某行较高的小样本结果称为稳定收益。完整后续控制学习对照见逐组开发矩阵。')
parts.append(table(['前期已闭合条件','A 严格完整成功','B 严格完整成功'],[
 ['旧 H24 权重，K12 / 200 ms','0/8','1/8'],
 ['旧 H24 权重，K6 / 100 ms','2/8','0/8'],
 ['旧 H24 权重，K3 / 50 ms','1/8','1/8'],
 ['匹配 K 后端 8 遍；A K6 / B K3','2/8','1/8'],
 ['真正 H12 前后端 8 遍；A K6 / B K3','0/8','3/8'],
]))
para('本轮选择依据是上一冻结输入缓存对照已完整闭合：A 0/16、B 1/16，近孔 60 mm 到 15 mm 之前仍有大量失败。将此前仅用于局部后端学习的实际执行数据用于原前端的有界适配，再重建下游输入并训练局部头。这同时改变前端与其匹配局部后端，是完整策略对照，不能把差异单独归因于前端。'+link('事前决定与边界','frontend_adapt12501_learning_decision.json')+' 固定了预算、数据、参照、初态和停止点。')
para('训练数据保持 125 条训练历史、6 条验证历史：训练共 41,886 个真实历史拍，其中 26,165 个实际执行监督拍、18,242 个中心门正值监督拍。125 为历史条数，不能称 125 个独立初态 family。最新 7 条真实纠偏后缀贡献 1,182 个执行标签，其余 118 条提供 24,983 个标签；本轮没有新增采集，也没有加入未执行教师建议。学生前缀和交权过渡继续作为真实历史，监督 mask 保持；全部标签单位权重。原六条验证历史不进入优化器，完整历史拟合中的验证监督拍为 1,843。')
parts.append(table(['项目','A','B'],[
 ['前端语义','q_reached[t] = q[t+1]，保留原几何监督','u_expert[t]，实际专家绝对目标命令'],
 ['预测 H / 提交 K','24 / 6','真正 12 / 3（非截取 H24）'],
 ['扩散采样','DDIM16','DDIM16'],
 ['前端训练','8 完整遍 / 504 AdamW / 504 EMA','8 完整遍 / 504 AdamW / 504 EMA'],
 ['实际轨迹访问','1,000','1,000'],
 ['每个执行标签的不同更新曝光','8，未覆盖 0','8，未覆盖 0'],
 ['重叠未来目标槽','410,392','209,320'],
 ['局部头训练','60 完整遍 / 10,852 更新','60 完整遍 / 10,852 更新'],
 ['正梯度 / 零梯度更新','8,935 / 1,917','8,935 / 1,917'],
 ['局部训练监督曝光','1,569,900；各标签 60 个不同更新','1,569,900；各标签 60 个不同更新'],
 ['原后端核心更新','0，所有继承张量逐值冻结','0，所有继承张量逐值冻结'],
 ['最终固定选择','milestone_epoch_8.pt + comparison_epoch_60.pt','milestone_epoch_8.pt + comparison_epoch_60.pt'],
]))
para('前端以原 EMA 权重开始，fresh AdamW，lr=3e-5，betas=(0.95,0.999)，weight_decay=1e-6，梯度裁剪 1，EMA power=0.75；冻结 DINO，原动作、本体和几何 affine 保持。前端每批两条完整历史，尾部 singleton 保留；目标槽重叠次数不当作不同更新曝光。局部头为中心门控 MLP 197→256→256→29，共同初始化，AdamW lr=1e-4、weight_decay=1e-4，四源分组、32 拍块、固定 128 监督拍 loss 分母，只优化六个新增参数张量；门正值资格不证明每个标签单独有非零梯度。')
para('前端变化后，A/B 分别重新生成全部 131 条匹配 nominal 历史，绑定新前端 SHA、H/K/DDIM16。局部训练显式复用冻结父本产生的 197 维输入、29 维 raw 和实测门，每角色缓存 125 条 / 41,886 帧 / 38,032,488 bytes；验证缓存数为 0，部署仍运行完整控制器。原修复估计器、原生执行器和动作语义保持。'+link('完整训练审计','frontend_adapt12501_local_training_complete.json')+' 包含所有最终身份和实际年龄。')
para('真实 CUDA 门禁用 622 帧实际新历史完成加载、两次丢弃短更新、初始 raw/继承状态、零门状态保持及串行/批量缓存对照。A/B 计划最大差约 9.54e-7 / 1.07e-6，mask 和 cursor 逐值相同，不能称全部 FP32 算术逐值相同；临时更新全部排除正式学习年龄。B 的 H12 加载核验 195 个张量精确继承、零未匹配、未截取输出。')
para('以下权重均保留本机。用 `R = outputs/visuotactile/run/ab_next_stage_20261203_01` 解释路径；后端文件含冻结核心与已学局部头，必须与本行前端成对加载。')
weightrows=[]
for row in train['rows']:
    for name,key in [('前端','frontend'),('后端','backend')]:
        weightrows.append([row['role'],name,'`R/'+str(Path(row[key]).relative_to(ROOT))+'`','`'+row[key+'_sha256']+'`'])
parts.append(table(['角色','组件','本机路径','SHA-256'],weightrows))
parentrows=[]
for role in 'AB':
    reg=read(f'frontend_adapt12501_local_{role}_e60_attempt01/registration.json')
    for name,k in [('原前端','source_frontend'),('原后端','parent_backend')]:
        parentrows.append([role,name,'`R/'+str(Path(reg[k]).relative_to(ROOT))+'`','`'+reg[k+'_sha256']+'`'])
parts.append(table(['角色','继承组件','本机路径','SHA-256'],parentrows))
para('参照是 `frozen_feature_training01_local_{A,B}_e60_attempt01` 的完整策略：同 125/6 池、同局部初始化与 60 遍训练、同冻结输入缓存计算，但前端未做本次适配。其 A/B 后端 SHA 分别为 `0e591872dab039a03b24937c6e49be9666232772edc5fef508d1105a16db5927` / `8cb89a3368252ad234971e23b2a4f19b9598d22fddea0ae6f2b5b9c9124b5207`。这是对照参照，不代表历史最佳或已晋升。')
para('训练源位于 `R/sensor_takeover01_attempt01/learning_data_attempt01/{A,B}/state_data`；A/B data.json SHA 为 `72818b159c8943a62227cca2d4181b71b111b48778fca302efcf4134870be9dc` / `1b46bad2fcf60bf0bdd056506cb71b5d36590f6b3555270a48fddcb4e1ccfd6e`。A 前端 affine SHA 为 `b62c366d37bb554cf88cc970d40fd84ce79b304d6b306c2735925bba2a7e0c34`，B 前端及命令后端 affine 为 `779baae89d0b06cddc26d5b1e7b77239e9776c1f29cda31ab0bfaabd96124117`。几何缓存为 `R/sensor_geometry_sensor_takeover01_v1`，各训练 registration 保存估计器、标定、资产、归一化和依赖 SHA。')
starts=[x[0] for x in train['owner_intervals']];ends=[x[1] for x in train['owner_intervals']]
evalstarts=[x[0] for x in eval['owner_intervals']];evalends=[x[1] for x in eval['owner_intervals']]
para(f"时间均为北京时间。两路训练从 {stamp(min(starts))} 到 {stamp(max(ends))}，owner 区间并集 **{train['owner_union_s']/60:.3f} 分钟**；完整自主评估从 {stamp(min(evalstarts))} 到 {stamp(max(evalends))}，并集 **{eval['owner_union_s']/60:.3f} 分钟**。从训练启动到两路评估全部退出的实际跨度为 **{(max(evalends)-min(starts))/60:.3f} 分钟**，上传与文档收尾另计。实测替代此前 30–60 分钟学习、15–25 分钟评估的估计。")
timingrows=[]
for role in 'AB':
    front=read(f'frontend_adapt12501_frontend_{role}_audit.json')
    cache=read(f'frontend_adapt12501_local_{role}_e60_attempt01/{role}/backend/cache_complete.json')
    rear=read(f'frontend_adapt12501_local_{role}_e60_attempt01/{role}/backend/{role}/training/finished.json')
    tr=next(x for x in train['rows'] if x['role']==role)
    timingrows.append([role,f"{front['wall_s']/60:.3f}",f"{cache['wall_s']/60:.3f}",f"{rear['wall_s']/60:.3f}",f"{tr['frozen_feature_build_s']:.3f}"])
parts.append(table(['角色','前端阶段分钟','131 条匹配缓存分钟','局部训练 wall_s/60','197 维缓存准备秒'],timingrows))
para('上述子阶段计时口径不同，缓存准备可能落在 setup 而不在局部 wall_s 内，不能简单相加替代 owner 并集。owner 并集包含加载、门禁、匹配缓存、验证、保存与等待，不是 GPU 小时；两路并行也不把各自用时相加。上一冻结输入缓存对照的全链训练从 15.906 分钟降至 8.837 分钟，观测比值 1.800；共享机器不同时段且包含等待，只说明该整轮观测，不是独立 GPU kernel 测速。本轮增加前端学习和重建缓存，26.225 分钟不能与上一仅局部训练直接计算加速比。')
para('完整自主开发使用旧组 `291203000–007` 和已打开较新组 `291204000–007`，各组 A/B 成对；原资产、100 mm 布局与原生成功标准保持。每个合法机会从抓取开始运行至原生完整成功或失败结束，专家禁用、不用真值决策，无前缀接管或人工插入。碰撞初态不替换，物理失败不重跑；预登记仅允许动作前启动技术恢复，本轮实际启动重试数见下表。')
parts.append(table(['角色','合法成功/合法完整','动作前启动重试','成功初态','配对胜/负/同成/同败','保守配对 95% 差值区间 pp'],[
 [role,f"{summaries[role]['confirmed_success']}/{summaries[role]['legal_complete']}",summaries[role]['startup_technical_attempts'],str(summaries[role]['successes']),'/'.join(str(summaries[role]['paired'][k]) for k in ['wins','losses','both_success','both_failure']),str([round(x,2) for x in summaries[role]['paired']['conservative_paired95_pp']])] for role in 'AB']))
para(f"配对统计只使用两策略都合法完整的机会；严格机会成功率仍保留非法与未知分母。可观测初态共 {eval['initial_pairs']} 对，{eval['initial_exact']} 对逐值相同、{eval['initial_within_1e5']} 对在 1e-5 容差内；不等于 PhysX 隐藏状态精确重放。保守区间基于配对不一致项的同时精确二项界，小样本与反复开发选择限制均保留；不使用退化的零宽 bootstrap 区间宣称确定性。")
stagenames={'held12':'持稳至少 12 拍','held_near_hole60':'持物到孔旁 60 mm','first_native15mm_gate':'到达原生 15 mm 门','native_cumulative10_first_subgoal':'达到首个子目标'}
parts.append(table(['阶段','A 计数','B 计数'],[[v,a['stages'][k],b['stages'][k]] for k,v in stagenames.items()]))
para('相对同 125 池的冻结前端完整参照，A 仍为 0/16，B 仍为 1/16。B 的参照成功初态 291204005 在本轮失败，本轮成功 291203007 在参照中失败；成功总数持平且原成功保留 0/1。持稳计数 A 由 11 降至 9、B 由 12 降至 7；持物到 60 mm 计数 A 由 11 降至 6、B 由 12 降至 4。本轮没有建立完整任务收益，不能用离线拟合下降掩盖抓持和搬运阶段的退步；这些小样本计数也不构成单项因果解释。')
failnames={'before_stable_grasp':'未达到稳定抓持','held_before_near60':'已持稳、未到 60 mm','near60_before_15mm':'近 60 mm、未到 15 mm','15mm_before_first_subgoal':'到 15 mm、未达首子目标','after_first_subgoal':'首子目标后仍未完整成功','illegal_initialization':'非法初态','technical_unknown':'技术未知','success':'完整成功'}
parts.append(table(['最终阶段分类','A','B'],[[name,a['failures'].get(key,0),b['failures'].get(key,0)] for key,name in failnames.items()]))
para('阶段是由完整回合数值轨迹作事后归类，可以说明失败集中在哪里，不能证明单一因果瓶颈。'+link('全部 32 机会逐例结果','frontend_adapt12501_local_audit_v1/episodes.csv')+'、'+link('自主审计与时延','frontend_adapt12501_local_audit_v1/summary.json')+' 保留全部成功、失败、非法与未知记账。')
parts.append(table(['角色','统计拍','批步数','完整循环 p50 / p95 ms','控制器 p50 / p95 ms','DINO p50 / p95 ms'],[
 [row['role'],{'all':'全部暖态','planning':'含重规划','ordinary':'普通反馈'}[row['phase']],row['unique_batch_steps']]+[f"{row[k]['p50']*1000:.2f} / {row[k]['p95']*1000:.2f}" for k in ['observation_to_next_observation_s','controller_s','dino_s']] for row in eval['timing']]))
para('前端仿真重规划 A=60/6=10 Hz（100 ms）、B=60/3=20 Hz（50 ms），后端反馈=60 Hz、动作=60 Hz、物理=120 Hz。上述 Hz 是仿真时钟频率；墙钟完整循环远高于 16.67 ms，未达到 60 Hz 实时。完整循环为本次观察到下一次观察，包含控制、渲染/仿真及同步；每个批步只计一次、全部活跃 lane 均超过 12 拍后才纳入暖态，含任一 lane 重规划的批步归入规划组。嵌套计时不能相加，双 lane 吞吐也不能当作单环境控制频率。')
parts.append(table(['角色/组','近 60 mm 位置 P95 mm','全程最大位置 mm','全程最大旋转 °','最长陈旧拍'],[
 [x['role']+'/'+x['cohort'],f"{x['near60_position_mm'].get('p95',float('nan')):.4f}",f"{x['position_mm']['maximum']:.3f}",f"{x['rotation_deg']['maximum']:.3f}",x['max_stale']] for x in geom['summary']]))
para('以上估计误差使用事后真值评分，真值没有输入策略或门控；同拍条件与评分对齐。近孔分位数不能掩盖全程失锁、跳变或旋转大误差，也不能将全部控制失败归因于感知。'+link('全程与近孔几何审计','frontend_adapt12501_local_online_geometry_audit.json')+' 保存各回合与重初始化事件。')
para('离线拟合对全部 131 条完整因果历史各自重放：旧完整策略用旧前端自己的 nominal，新完整策略用新前端自己的 nominal；实际观测、执行标签、mask 和几何一致。未向旧策略强塞新前端计划，也不声称改变前端后远区命令保持。下表为执行标签上的手部命令 MSE（rad²），属于条件拟合，不是自主成功率。')
fitrows=[]
for role in 'AB':
    for split,label in [('old_train118','旧 118 训练'),('new_actual_suffixes','最新 7 后缀'),('validation6','固定 6 验证')]:
        old=next(x for x in fit['summary'] if x['role']==role and x['split']==split and x['region']=='all' and x['variant']=='frozen_frontend125')
        new=next(x for x in fit['summary'] if x['role']==role and x['split']==split and x['region']=='all' and x['variant']=='adapted_frontend125')
        fitrows.append([role,label,new['ticks'],f"{old['hand_mse_rad2']:.7g}",f"{new['hand_mse_rad2']:.7g}",f"{100*(new['hand_mse_rad2']/old['hand_mse_rad2']-1):+.2f}%"])
parts.append(table(['角色','分区','执行标签拍','参照 MSE','本轮 MSE','相对变化'],fitrows))
para('最新后缀的手部拟合略降，但验证没有一致改善，臂部误差也没有普遍下降。'+link('完整 arm/hand/门区拟合','frontend_adapt12501_trained_fit_cpu.json')+' 提供完整数值，不把拟合收益解释为专家救回或闭环泛化。')
para('![本轮实际训练与条件验证曲线](evidence/ab_next_stage_20261203_01/frontend_adapt12501_report/training_curves.png)')
para('曲线来自实际逐更新/逐轮日志，'+link('CSV','frontend_adapt12501_report/training_curves.csv')+' 与 '+link('PDF','frontend_adapt12501_report/training_curves.pdf')+' 可复核。前端日志验证沿用原 teacher-forced DDIM16/commit12 诊断，不是部署 K6/K3 的闭环结果；局部后端验证使用匹配 nominal。A/B 语义和损失项不同，不能直接按 loss 大小排序策略；固定末轮选择没有按曲线最低点回选。')
para('本轮结果限制明确：两个开发组都被反复打开；只有每角色 16 个登记机会；初态只代表当前很窄的扰动域；未做封存终测或真实硬件验证；共享机器墙钟不是隔离推理基准；训练标签与自主访问状态不同，离线拟合不能替代闭环。未证明可靠成功率提高，也没有达到 80–90%。原正式 A/B 与全部候选/失败/来源保持，最终 `291203200–231` 仍封存。')
para('复核入口为 `.venv_isaacsim/bin/python`，环境 `PYTHONPATH=.:rl_games OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`。下列结果审计只读取原始证据并重写汇总文件，不启动物理或正式学习；原运行命令保存在逐作业 `project_job_started.json`、`plan.json` 和配置中，既有闭合 root 不得重跑。')
para('本机 Python 3.11.15、PyTorch 2.7.0+cu128、CUDA build 12.8，GPU 为 NVIDIA GeForce RTX 4090 D（24,564 MiB）、驱动 590.48.01。'+link('环境回执','frontend_adapt12501_report_environment.json')+' 与 '+link('实际评估源码校验','frontend_adapt12501_report_source_verification.json')+' 可核对；A/B 各 363 项登记源码 SHA 保持。共用 GPU 上的无关进程未改动。')
para('```bash\nPYTHONPATH=.:rl_games .venv_isaacsim/bin/python outputs/visuotactile/run/ab_next_stage_20261203_01/staging/frontend_adapt12501/audit_complete.py\nPYTHONPATH=.:rl_games .venv_isaacsim/bin/python outputs/visuotactile/run/ab_next_stage_20261203_01/staging/frontend_adapt12501/audit_trained_eval.py\nPYTHONPATH=.:rl_games .venv_isaacsim/bin/python outputs/visuotactile/run/ab_next_stage_20261203_01/staging/frontend_adapt12501/audit_trained_geometry.py\n```')
para('训练及评估统一入口为 `python -m tools.tight_project {train,evaluate} --job <显式 JSON>`；本轮四份配置在 `configs/experiments/ab_next_stage_20261203/frontend_adapt12501_local_{A,B}_e60_attempt01.json` 与 `frontend_adapt12501_local_eval_{A,B}_e60_attempt01.json`。只记录复现配置，不授权再次派发；重新运行需要新指令、新 root 和有效 session。')
para('发布内容包括本轮代码/配置、完整实际更新回执、压缩日志、轻量数值轨迹与结果、身份清单、训练曲线和本报告；原始 RGB-D、HDF5、视频、权重与大缓存继续留本机。'+link('发布 manifest','manifest.json')+' 逐文件列出 SHA-256 和 bytes；数值 `.npz` 为轻量轨迹，不是原始图像。Git 历史与此前发布证据保留。')
para(f"截至 {stamp(stop['completed_utc'])}，训练、评估、监控及本轮调度进程已退出；"+link('进程闭合核验','frontend_adapt12501_process_closure.json')+' 与 '+link('用户停止指令回执','frontend_adapt12501_stop_after_round.json')+' 已保存。未运行的在线 PPO 草稿仍只作为本机暂存，不代表训练或物理验收。本轮上传与交付完成后停止，无后续自动实验。')
out=PROJECT/'research_docs/AB_FRONTEND_ADAPT125_20261204_REPORT.md'
out.write_text(''.join(parts).rstrip()+'\n')
print(json.dumps(dict(report=str(out),bytes=out.stat().st_size,training_minutes=train['owner_union_s']/60,evaluation_minutes=eval['owner_union_s']/60)))
