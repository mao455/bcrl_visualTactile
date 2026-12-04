from pathlib import Path
r=Path('outputs/visuotactile/run/ab_next_stage_20261203_01');p=r/'staging/publish_reliable_results.py';s=p.read_text().replace('reliable_local_r04','sensor_teacher01_local').replace('reliable_gate_learning','sensor_teacher01_learning')
start=s.index("for name in ['sensor_teacher01_local_training_complete.json'");end=s.index('title=',start)
s=s[:start]+'''for name in ['sensor_teacher01_local_training_complete.json','sensor_teacher01_local_online_geometry_audit.json','sensor_teacher01_local_learning_transition01.json','sensor_teacher01_local_eval_transition01.json','sensor_teacher01_source_installation.json','sensor_teacher01_learning_decision.json','sensor_teacher01_native_replay.json','sensor_teacher01_source_diagnostics.json','sensor_teacher01_source_diagnostics_retired_v1.json','sensor_teacher01_parent_fit_cpu.json','sensor_teacher01_trained_fit_cpu.json','sensor_teacher01_oldcenter_endpoint_diagnostic.json','sensor_teacher01_trained_endpoint_diagnostic.json','sensor_teacher01_cpu_transition.json','development_matrix_v5.json','development_matrix_v5.csv','development_matrix_v5.md']:
 p=ROOT/name
 if p.exists():copy(p)
for p in (ROOT/'staging/sensor_teacher01_learning').rglob('*'):
 if p.is_file() and p.suffix in ['.py','.json','.log']:copy(p)
for name in ['sensor_teacher01_rollout_label_diagnostics.py','sensor_teacher01_rollout_label_diagnostics_retired_v1.py','sensor_teacher01_source_diagnostics.log','sensor_teacher01_source_diagnostics_retired_v1.log','sensor_teacher01_fit_cpu.py','sensor_teacher01_endpoint_diagnostic.py','sensor_teacher01_native_replay.py','sensor_teacher01_native_replay.log','advance_sensor_teacher01_cpu.py','publish_sensor_teacher01_results.py','publish_sensor_teacher01_progress_failed_v1.py','prepare_sensor_teacher01_publisher.py','commit_sensor_teacher01_progress.py']:
 p=ROOT/'staging'/name
 if p.exists():copy(p)
''' + s[end:]
s=s.replace('传感质量门60轮学习完成','实际传感教师118池60轮学习完成')
s=s.replace("{r['role']}60完整轮/{r['actual_adapter_updates']}","{r['role']}60完整轮/{r['actual_adapter_updates']}")
s=s.replace('原22422实际执行标签和22224质量门正值标签各60不同更新','24983实际执行标签和17160中心门正值标签各60不同更新')
start=s.index("summary+='同110训练");end=s.index('if audit:',start)
s=s[:start]+"summary+='原110训练加8条新登记、真实传感条件教师完整示范，6验证保持；原22422标签、mask、30样本affine、原冻结完整父本及共同初始化、中心MLP197→256→256→29、修复估计/DDIM16/执行器保持。新增2561实际执行标签、其中1394中心门正值；数据及更新数同时变化，不能称等更新对照。无未执行建议overlay。124匹配缓存完成，116旧缓存所有输入/张量/视觉/父本/采样核验后仅重绑定数据SHA，8新源重新生成。\\n\\n'\n"+s[end:]
start=s.index("summary+='A H24/K6");end=s.index("summary+='80–90%",start)
s=s[:start]+'''summary+='A H24/K6、B真正H12/K3，DDIM16；仿真前端10/20Hz、反馈/动作60Hz、物理120Hz，不代表墙钟实时。433真实新示范CUDA加载、临时2步、初始raw/冻结core状态及零门保持通过；临时更新不计正式年龄。串行nominal复核最大差约1.03e-6rad。\\n\\n'
if audit:
 summary+='本轮各组完整开发、合法配对、失败阶段与真实时延分别审计；重复打开开发不能称独立终测，不以教师8/8替代学生成功率。下一学习决定以完整自主结果为依据。\\n\\n'
else:summary+='训练完成后已接续两角色各16完整自主开发，尚无本轮闭合自主结果。\\n\\n'
summary+='并行CPU已独立重放全部8条实际教师完整循环历史，原始输出逐值一致；实际原生归一化动作、执行后弧度目标及达到关节状态分别核验。离线源诊断v1误把归一化submitted_action与弧度相减，已退役保留并修正；原训练始终取target_after_rad，无标签或训练变动。数值发布首版读取不存在的expert_raw_mean而停止，原脚本保留；实际字段为expert_raw_policy_mean_before_clip，后续独立重放已显式核验。\\n\\n'
''' +s[end:]
s=s.replace('质量门A/B各60完整轮/9311实际更新','实际传感教师118池A/B各60完整轮/10331实际更新')
s=s.replace("reliable_closed_copy_receipts.json",'sensor_teacher01_closed_copy_receipts.json').replace('reliable_training_copy_receipts.json','sensor_teacher01_training_copy_receipts.json')
s=s.replace("p.name!='manifest.json'","p!=out/'manifest.json'")
(r/'staging/publish_sensor_teacher01_results.py').write_text(s)
