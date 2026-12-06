from round2 import *
c=sqlite3.connect(W/'snapshot.sqlite');c.row_factory=sqlite3.Row
before={x['path']:dict(x) for x in c.execute('select * from before')};after={x['path']:dict(x) for x in c.execute('select * from final')};c.close()
deleted=[json.loads(l) for l in open(W/'deletions.jsonl')];dpaths={a['path'] for a in deleted};keep=json.load(open(W/'keep_paths.json'))
raw={};features={};eprefix=set()
for role in 'AB':
 base=AR/'learning'/role;data=json.load(open(base/'state_data/data.json'))
 for ident,e in data['entries'].items():
  p=pathlib.Path(e['path']).resolve();raw[rel(p)]={role,ident};eprefix.add(rel(p.parent.parent if p.parent.name=='demonstration' else p.parent))
  features[rel((base/'state_data/perception'/(ident+'.pt')).resolve())]={role,ident}
modelpaths={e['path'] for e in json.load(open(W/'retained_models.json')) if e['path'].endswith(('.pt','.pth'))}
def category(p,a):
 if not stat.S_ISREG(a['mode']):return 'directory_or_symlink_blocks'
 if p.startswith('outputs/visuotactile/data/close_v4/'):return 'original400'
 if p in raw:return 'current261_full_sensor_trajectories'
 if p in features:return 'current261_frozen_visual_features'
 if '/statistics' in p or '/normaliz' in p:return 'normalization'
 if p.startswith(('pretrained_policy/','pretrained_assembly/')):return 'released_experts_and_upstream_weights'
 if p in modelpaths or (p.startswith(rel(AR)+'/') and p.endswith(('.pt','.pth')) and ('/training/' in p or 'initialization' in p)):
  return 'published_comparison_current_and_parent_model_states'
 if any(p.startswith(pre+'/') for pre in eprefix):return 'retained_full_prefix_suffix_numeric_history_and_episode_evidence'
 if p.startswith(rel(AR)+'/') or p.startswith(rel(DIAG)+'/'):return 'pending_chain_nominal_numeric_RNG_logs_and_receipts'
 if p.startswith(('outputs/maintenance_20261123/','outputs/project_archive/','.git/','outputs/experiments/')) or not p.startswith('outputs/'):
  return 'source_Git_archive_isolated_delivery_and_maintenance'
 return 'compact_historical_results_configuration_training_logs_and_evidence'
# Assign an inode once, preferring actual future raw/feature/model paths over cost-free aliases.
priority={'original400':0,'current261_full_sensor_trajectories':1,'current261_frozen_visual_features':2,'published_comparison_current_and_parent_model_states':3,'normalization':4}
ordered=sorted(after.items(),key=lambda kv:(priority.get(category(*kv),10),kv[0]))
unique={};cats=collections.Counter();runs=collections.Counter();runcats=collections.defaultdict(collections.Counter);large=[]
for p,a in ordered:
 key=a['device'],a['inode']
 if key in unique:continue
 unique[key]=(p,a);cat=category(p,a);cats[cat]+=a['allocated'];run=runof(p);runs[run]+=a['allocated'];runcats[run][cat]+=a['allocated']
 if a['allocated']>=1048576:
  consumers=keep.get(p,[])
  large.append(dict(path=p,category=cat,allocated_bytes=a['allocated'],logical_bytes=a['size'],device=a['device'],inode=a['inode'],nlink=a['nlink'],consumers=consumers))
with (W/'remaining_large_files.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['path','category','allocated_bytes','logical_bytes','device','inode','nlink','task_entry_manifest_json'])
 for a in large:w.writerow([a[k] for k in ['path','category','allocated_bytes','logical_bytes','device','inode','nlink']]+[json.dumps(a['consumers'],ensure_ascii=False)])
# Unique-inode before/after identity accounting: concurrent additions/growth separate from our unlink release.
def inode_map(rows):
 d={}
 for p,a in rows.items():d.setdefault((a['device'],a['inode']),a['allocated'])
 return d
bi=inode_map(before);ai=inode_map(after);added=sum(v for k,v in ai.items() if k not in bi);grown=sum(max(v-bi[k],0) for k,v in ai.items() if k in bi);shrunk=sum(max(bi[k]-v,0) for k,v in ai.items() if k in bi)
own_freed=sum(a['freed_allocated_bytes'] for a in deleted)
vanished=sum(v for k,v in bi.items() if k not in ai);external_missing=vanished-own_freed
changes=[]
for p,a in after.items():
 old=before.get(p)
 if old is None or (a['device'],a['inode'],a['size'],a['allocated'],a['mtime_ns'])!=(old['device'],old['inode'],old['size'],old['allocated'],old['mtime_ns']):changes.append(dict(path=p,before=old,after=a))
dump('concurrent_and_audit_changes.json',changes)
# Metadata audit directory is excluded from scanner to avoid measuring its SQLite while writing it.
def tree_usage(path):
 seen=set();logical=allocated=0;stack=[path]
 while stack:
  p=stack.pop();s=p.lstat();k=s.st_dev,s.st_ino
  if k not in seen:seen.add(k);logical+=s.st_size;allocated+=s.st_blocks*512
  if stat.S_ISDIR(s.st_mode):stack.extend(pathlib.Path(x.path) for x in os.scandir(p))
 return dict(logical_bytes=logical,allocated_bytes=allocated,inodes=len(seen))
foot=tree_usage(W);b=json.load(open(W/'before.json'));a=json.load(open(W/'final.json'))
freasons=collections.defaultdict(collections.Counter)
for x in deleted:
 freasons[x['reason']]['paths']+=1;freasons[x['reason']]['logical_bytes']+=x['logical_bytes'];freasons[x['reason']]['freed_allocated_bytes']+=x['freed_allocated_bytes']
rtasks={}
for run in runs:
 if run==ACTIVE:task='Pending recovery08: run_backend_recovery08 -> tools.tight_paired_learning/fresh_backend/anchor_continue -> paired_evaluate development + sealed test + collection CUDA noise; see retained_dependencies.csv and future_dependencies.csv.'
 elif run.startswith('outputs/visuotactile'):task='Original400 via outputs/visuotactile/data/close_v4/manifest.json; remaining small data manifests kept as evidence.'
 elif any(k in runcats[run] for k in ['current261_full_sensor_trajectories','current261_frozen_visual_features']):task='Current/next A228 or B231 train + validation6 via learning/A,B state_data/data.json and cache_index.json; tools.tight_fresh_train/Episode -> own-DP nominal -> matched rear. Only the listed source episodes/features remain heavy.'
 elif run in ['tight_entry_phase_20261121_01','tight_exposure50_20261119_01']:task='Frozen24/published paired models via research_docs/evidence/tight_entry_final24_20261122_01/registration.json; course.demo A_130_50; current-session protected SHA gate also reads entry model endpoints.'
 elif run.startswith(('outputs/maintenance','outputs/project_archive','.git','outputs/experiments')):task='Source/Git/isolated first-round delivery and cleanup audit; no claimed training payload consumer.'
 else:task='Compact historical outcomes/configuration/loss evidence retained in place; no future heavy-payload reader.'
 rtasks[run]=task
remaining=[dict(run=k,allocated_bytes=v,GiB=v/G,categories=dict(runcats[k]),task=rtasks[k]) for k,v in runs.most_common()]
dump('remaining_directories.json',remaining)
with (W/'remaining_directories.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['run_or_directory','allocated_bytes','GiB','task_and_entry','category_bytes_json'])
 for x in remaining:w.writerow([x['run'],x['allocated_bytes'],x['GiB'],x['task'],json.dumps(x['categories'])])
summary=dict(as_of=now(),timezone='Asia/Shanghai UTC+08:00',scope='Full-project regular files, symlinks and directories by unique(dev,inode), including .git and previous maintenance. New round2 ledger is measured separately after scanner closure.',before_project_allocated_bytes=b['allocated_bytes'],after_project_excluding_round2_allocated_bytes=a['allocated_bytes'],round2_audit_allocated_bytes=foot['allocated_bytes'],after_project_including_round2_allocated_bytes=a['allocated_bytes']+foot['allocated_bytes'],round2_deleted_paths=len(deleted),round2_logical_deleted_bytes=sum(x['logical_bytes'] for x in deleted),round2_actual_freed_allocated_bytes=own_freed,round2_actual_freed_GiB=own_freed/G,hardlink_alias_deletions_without_release=sum(x['nlink_before']>1 for x in deleted),concurrent_new_inode_bytes=added,concurrent_existing_inode_growth_bytes=grown,concurrent_existing_inode_shrink_bytes=shrunk,external_missing_inode_bytes=external_missing,net_added_excluding_new_round2_audit_bytes=a['allocated_bytes']-b['allocated_bytes']+own_freed,net_added_including_new_round2_audit_bytes=a['allocated_bytes']+foot['allocated_bytes']-b['allocated_bytes']+own_freed,balance_check=b['allocated_bytes']-own_freed+added+grown-shrunk-external_missing==a['allocated_bytes'],df_before=b['df_start'],df_after=df(),remaining_categories=dict(cats),remaining_directories=remaining,reasons={k:dict(v) for k,v in freasons.items()},verification=json.load(open(W/'retention_verification.json')),training_status='A/B frontend60/10200 completed;06 and07 failed/stopped,08 prepared_unactivated, no active Tight process at final check; no restart',round1_release_excluded_bytes=15909392384,historical_20261119_release_excluded_GiB=85.988,limitations='No new full HDF5/feature payload SHA; SHA identities cross-checked from existing headers/manifests and fresh inode/size/mtime. No GPU/inference/retraining or source changes. Historical exporter raw-failures-preserved prose superseded by authorized38-capture cleanup; all numeric/RNG/result inputs needed by pending noise audit retained.')
dump('final_summary.json',summary)
# Preserve prior delivery and replace the original current summary with current, cumulative identities.
old=O/'final_summary.json';hist=O/'final_summary_round1.json'
if not hist.exists():hist.write_bytes(old.read_bytes())
old.write_text(json.dumps(dict(current_round='round2',round2=summary,round1_summary='final_summary_round1.json',all_rounds_deletions='deletions.csv',round1_source_delivery='README_ROUND1.md'),ensure_ascii=False,indent=2)+'\n')
old=O/'README.md';hist=O/'README_ROUND1.md'
if not hist.exists():hist.write_bytes(old.read_bytes())
# Human report with byte totals and exact pending consumers; complete tables remain filterable.
lines=['# Tight-Insertion 第二轮磁盘清理交付','',f'时间：{summary["as_of"]}，Asia/Shanghai（UTC+08:00）。本轮实际删除 **{len(deleted):,} 个路径**，按 unlink 时最后一个硬链接的分配块归因释放 **{own_freed/G:.6f} GiB**（`{own_freed}` 字节）。第一轮14.816776 GiB与11月19日85.988 GiB均未计入本轮。','',f'项目实占：**{b["allocated_bytes"]/G:.3f} → {(a["allocated_bytes"]+foot["allocated_bytes"])/G:.3f} GiB**（结束值含新账本，单独账本约{foot["allocated_bytes"]/G:.3f} GiB）。同期新增/增长按独立inode列在 final_summary.json；文件系统 df 受同盘其他项目影响，只作读数，不作为本轮释放依据。','',f'保留总量中，原始400条约{cats["original400"]/G:.3f} GiB，当前261条完整传感器原轨{cats["current261_full_sensor_trajectories"]/G:.3f} GiB，当前261份冻结视觉特征{cats["current261_frozen_visual_features"]/G:.3f} GiB。仅这三项已合计{(cats["original400"]+cats["current261_full_sensor_trajectories"]+cats["current261_frozen_visual_features"])/G:.3f} GiB（约{(cats["original400"]+cats["current261_full_sensor_trajectories"]+cats["current261_frozen_visual_features"])/1e9:.3f} GB），所以200 GB无法容纳明确要求保留的集合。模型、完整numeric前后缀、待跑nominal与恢复状态、Git/源码和小型证据另计，详见下面分类。','', '## 原训练真实状态','', 'A、B前端均60轮/10,200更新。主控06因后端准备的affine/suffix检查失败退出，恢复07在nominal重算时触发RAM reserve而退出；08已准备但未激活，交付复核无活动Tight进程。不能称全流程正常完成。未停止、暂停或重启作业；没有占用训练GPU、切换原HEAD、修改活动源码或推送。303个源码/配置SHA与inode复核保持；实际HEAD60e7b1f，分支feature/tight-entry-phase-20261121。','', '原始400、当前A234/B237条目（独立261条）、完整学生前缀与专家后缀、261个真实冻结张量、24条发布/基线/当前保护端点检查和08的159个已落盘nominal全部通过存在/大小/inode/mtime检查。668旧分类实际为261个张量+407个小型历史退役JSON回执；后者不当作特征或本轮释放。SHA为原回执交叉核对，未新读百GB载荷做哈希。','', '## 留存分类（独立inode，不重计硬链接）','', '|类别|字节|GiB|','|---|---:|---:|']
for k,v in sorted(cats.items(),key=lambda kv:-kv[1]):lines.append(f'|{k}|{v}|{v/G:.6f}|')
lines+=['','## 剩余最大目录及具体使用方','','|目录/run|GiB|任务、入口和清单|','|---|---:|---|']
for x in remaining[:18]:lines.append(f'|{x["run"]}|{x["GiB"]:.3f}|{x["task"]}|')
lines+=['','## 账本与证据','','- [原SQLite账本](../inventory.sqlite)：files的两轮删除状态、cleanup_round2逐文件实际释放、cleanup_round2_retained具体消费者；[完整CSV](../files.csv.gz)已刷新。','- [逐项删除CSV](deletions.csv)、[只追加删除日志](deletions.jsonl)、[全项目前后metadata SQLite](snapshot.sqlite)（before/after/final三张表，final为本轮最终扫描；不遍历软链接）。','- [剩余目录CSV](remaining_directories.csv)、[每个剩余大文件及消费者](remaining_large_files.csv)、[具体保留路径/入口](retained_dependencies.csv)、[数据池清单](datasets.json)。','- [逐例结果压缩CSV](case_results.csv.gz)及JSONL、retired_hdf5_case_evidence.json；原result/configuration/seed/失败原因/分母CSV和JSON仍在原处。','- [261特征与407回执逐文件审计](../../round2_feature_audit/features.csv)、[按来源分组](../../round2_feature_audit/groups.json)，无大型闲置冻结特征可删。','- [最终保留核对](retention_verification.json)、[原训练状态](training_status.json)、[并行新增/变更](concurrent_and_audit_changes.json)。','- 38个当前run已结束未准入采集的重型capture也已删；current_nonpool_raw_retirement_proof.json解释未来noise阶段只读numeric/RNG/结果，所有这些输入均保留。原exporter“raw failures保留”的旧文案不再代表本机实况。','- 另查明并删除旧native_dp_v2、旧formal DAgger池派生张量、6份closed-grasp缓存ZIP和5份已被epoch60替代的validation/partial权重；ZIP成员清单及删除理由保留。','', '冷文件永久删除后不再承诺逐帧重放退休实验。没有同盘搬家，没有清理其他项目或共享环境；不新跑GPU检查或重复78项源码回归。第一轮隔离源码、本地提交和78项CPU验证见[第一轮交付](../README_ROUND1.md)，本轮未改源码。']
(W/'README.md').write_text('\n'.join(lines)+'\n');old.write_text('当前交付为[第二轮磁盘清理](round2/README.md)。第一轮源码/文档/78项CPU回归保存在[第一轮交付](README_ROUND1.md)。\n\n'+'\n'.join(lines[2:6])+'\n')
print(json.dumps({k:summary[k] for k in ['before_project_allocated_bytes','after_project_including_round2_allocated_bytes','round2_actual_freed_GiB','net_added_including_new_round2_audit_bytes','balance_check','remaining_categories']},ensure_ascii=False),flush=True)
