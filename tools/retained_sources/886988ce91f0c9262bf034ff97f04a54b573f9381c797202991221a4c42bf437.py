from round2 import *
C=sqlite3.connect(W/'snapshot.sqlite');C.row_factory=sqlite3.Row
B={x['path']:dict(x) for x in C.execute('select * from before')}; C.close()
legacy=sqlite3.connect(O/'inventory.sqlite');legacy.row_factory=sqlite3.Row
META={x['path']:dict(x) for x in legacy.execute('select path,kind,episode,seed,outcome,split,admission,generated_time,generation_source,sha256 from files')}
keep=collections.defaultdict(list);prefixes=[];datasets=[];cacheuses=collections.defaultdict(list);missing=[]
def add(p,task,entry,field=''):
 p=pathlib.Path(p)
 if not p.is_absolute():p=R/p
 try:
  if not p.is_relative_to(R):return
  key=rel(p);row=dict(task=task,entry=entry,field=field)
  if row not in keep[key]:keep[key].append(row)
  if p.is_symlink():
   q=p.resolve();key2=rel(q)
   if row not in keep[key2]:keep[key2].append(row)
 except (ValueError,OSError):return

def pref(p,task,entry):
 p=pathlib.Path(p)
 if not p.is_absolute():p=R/p
 prefixes.append((rel(p),task,entry))
 if p.is_symlink():prefixes.append((rel(p.resolve()),task,entry))
 add(p,task,entry)

# The paused/pending chain is not retired, including prepared recovery08 and all old attempts in this one run.
pref(AR,'current_pending_training_recovery_and_paired_evaluation','tools.tight_paired_learning; tools.tight_paired_evaluate; run_backend_recovery08.py')
pref(DIAG,'current_pending_training_driver_monitor_recovery','outputs/diagnostics/'+ACTIVE+'/BACKEND_RECOVERY08_REGISTRATION.json')
pref(R/'outputs/visuotactile/data/close_v4','original400_explicit_preservation','outputs/visuotactile/data/close_v4/manifest.json')
# Small normalizers/configurations are cheap; explicit model and state bindings below remain intact.
for p,row in B.items():
 if '/statistics' in p or '/normaliz' in p:
  add(p,'normalization_for_retained_pairs_and_current_pool','configuration/checkpoint statistics_sha256')
# True current pools and original180 parent dataset, not historical inventory refs.
bases=[AR/'learning'/r for r in 'AB']+[AR/'common180_parents'/r for r in 'AB']+[AR/'shared_demo_preparation'/r for r in 'AB']
for base in bases:
 dr=base/'state_data';dp=dr/'data.json'
 if not dp.exists():continue
 data=json.load(open(dp));task='current_next_DAgger_pool_and_full_history'
 pref(dr,task,rel(dp))
 datasets.append(dict(manifest=rel(dp),resolved=rel(dp.resolve()),splits={k:len(v) for k,v in data['splits'].items()},entries=len(data['entries'])))
 for ident,e in data['entries'].items():
  raw=pathlib.Path(e['path']);add(raw,task,rel(dp),f'entries.{ident}.path')
  # Preserve the whole admitted episode: complete prefix, legal suffix, trace, numeric and result.
  episode=raw.parent.parent if raw.parent.name=='demonstration' else raw.parent
  pref(episode,task,rel(dp)+':'+ident)
 for ci in [base/'cache_index.json']:
  if not ci.exists():continue
  idx=json.load(open(ci));add(ci,task,rel(dp))
  for ident,e in idx.get('entries',{}).items():
   q=pathlib.Path(e['path']);add(q,'current_frozen_features_DP_nominal_rear',rel(ci),ident)
   cacheuses[rel(q.resolve())].append(dict(manifest=rel(ci),identity=ident,source_data=rel(dp),source_path=data['entries'].get(ident,{}).get('path'),expected=e,encoder_sha256=idx.get('dino_sha256'),encoder_revision=idx.get('dino_revision'),visual_arithmetic_sha256=idx.get('visual_arithmetic_sha256')))
# First delivery future consumer list, seeded by explicit DP/nominal/rear/eval stages (not broad refs graph).
for row in csv.DictReader(open(O/'runtime/future_dependencies.csv')):
 p=pathlib.Path(row['path']);add(p,'pending_stage:'+row['stage'],row['source'],row['role'])
# Released models and frozen24 complete policy comparisons; selected72 remains the accepted earlier complete baseline.
pairs=json.load(open(R/'research_docs/evidence/tight_entry_final24_20261122_01/registration.json'))['pairs']
models=[]
for name,v in pairs.items():
 for key in ['frontend','backend']:
  p=pathlib.Path(v[key]);add(p,'published_or_frozen24_comparison:'+name,'research_docs/evidence/tight_entry_final24_20261122_01/registration.json',key);models.append(dict(pair=name,kind=key,path=rel(p),sha256=v[key+'_sha256']))
for role in 'AB':
 for p,kind in [(RUN/'tight_long_20261117_01/round05/learning'/role/'training/best.pt','frontend'),(RUN/'tight_long_20261117_01/round05/learning'/role/'backend'/role/'training/best.pt','backend')]:
  add(p,'accepted72_complete_baseline:'+role,'research_docs/evidence/tight_long_20261117/final_decision.json',kind);models.append(dict(pair='accepted72_'+role,kind=kind,path=rel(p)))
# Entry parents are protected.json hash gates of the current session, even though reconstructed parents are now used.
protected=AR/'protected.json'
if protected.exists():
 for p,sha in json.load(open(protected)).items():
  add(p,'current_session_protected_SHA_gate',rel(protected));models.append(dict(pair='current_session_hash_gate',kind='bound_file',path=rel(pathlib.Path(p)),sha256=sha))
# Preserve each concrete path referenced by still-pending registry SHA bindings (path keys often hold full filenames).
for manifest in [DIAG/'BACKEND_RECOVERY08_REGISTRATION.json',AR/'registration.json']:
 if not manifest.exists():continue
 def strings(x):
  if isinstance(x,dict):
   for k,v in x.items():yield k;yield from strings(v)
  elif isinstance(x,list):
   for v in x:yield from strings(v)
  elif isinstance(x,str):yield x
 for s in strings(json.load(open(manifest))):
  if s.startswith(str(R)+'/') and '\n' not in s:
   p=pathlib.Path(s)
   if p.is_file():add(p,'pending_registry_identity_check',rel(manifest))
# Open files are a positive preservation gate. All project-own live commands recorded by baseline.
proc=json.load(open(W/'before_processes.json'));openinodes={(x['device'],x['inode']) for x in proc['open_project_files']}
for p,row in B.items():
 for pre,task,entry in prefixes:
  if p==pre or p.startswith(pre+'/'):
   add(p,task,entry)
 if (row['device'],row['inode']) in openinodes:add(p,'open_file','round2/before_processes.json')
# Preserve physical inodes underlying every needed alias; harmless zero-cost hardlinks may remain.
protected_inodes={(B[p]['device'],B[p]['inode']) for p in keep if p in B}
for p,row in B.items():
 if (row['device'],row['inode']) in protected_inodes and p not in keep:add(p,'hardlink_to_required_inode','round2/retained_dependencies.csv')
for p,uses in keep.items():
 if p not in B and not (R/p).exists():missing.append(dict(path=p,consumers=uses))
with (W/'retained_dependencies.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['path','task','entry_or_manifest','field','device','inode','logical_bytes','allocated_bytes'])
 for p,uses in sorted(keep.items()):
  s=B.get(p,{})
  for u in uses:w.writerow([p,u['task'],u['entry'],u['field'],s.get('device'),s.get('inode'),s.get('size'),s.get('allocated')])
dump('datasets.json',datasets);dump('retained_models.json',models);dump('missing_dependencies.json',missing)
# Review all668 real feature shards by actual manifests and their frozen-encoder contract.
features=[]
for p,m in META.items():
 if m['kind']!='frozen_visual_features' or p not in B or not stat.S_ISREG(B[p]['mode']):continue
 historical=[]
 for ref,field in legacy.execute("select referrer,field from refs where target=? and referrer like '%cache%index%.json'",(p,)):
  if len(historical)>=30:break
  q=R/ref
  if not q.exists():continue
  try:
   idx=json.load(open(q));historical.append(dict(manifest=ref,field=field,dino_sha256=idx.get('dino_sha256'),dino_revision=idx.get('dino_revision'),data_sha256=idx.get('data_sha256'),stride=idx.get('stride'),visual_arithmetic_sha256=idx.get('visual_arithmetic_sha256')))
  except (ValueError,OSError):pass
 uses=cacheuses.get(p,[]);decision='retain' if p in keep else 'delete_retired_feature'
 features.append(dict(path=p,logical_bytes=B[p]['size'],allocated_bytes=B[p]['allocated'],device=B[p]['device'],inode=B[p]['inode'],decision=decision,current_consumers=uses,historical_encoder_dataset_bindings=historical,reason='Actual current A/B or shared-demo/parent cache index consumer' if p in keep else 'Only retired dataset/cache consumers; no current or pending pool/nominal/rear/eval consumer; user waives rebuild proof'))
dump('feature_audit.json',features)
with (W/'feature_audit.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['path','logical_bytes','allocated_bytes','decision','current_manifests','identities','encoder_sha256','historical_manifests','reason'])
 for a in features:w.writerow([a['path'],a['logical_bytes'],a['allocated_bytes'],a['decision'],';'.join(sorted({u['manifest'] for u in a['current_consumers']})),';'.join(sorted({u['identity'] for u in a['current_consumers']})),';'.join(sorted({u['encoder_sha256'] or 'unknown' for u in a['current_consumers']})),';'.join(h['manifest'] for h in a['historical_encoder_dataset_bindings']),a['reason']])
# Retire heavy artifacts only in this project's closed experiment runs. Compact JSON/CSV, configs and logs remain.
media={'.png','.jpg','.jpeg','.mp4','.webm','.avi','.mov','.gif','.bmp','.tif','.tiff'}
plan=[];byrun=collections.defaultdict(lambda:collections.Counter())
for p,s in B.items():
 if not p.startswith('outputs/visuotactile/run/') or p in keep or not stat.S_ISREG(s['mode']):continue
 if ACTIVE in p:continue
 n=pathlib.Path(p).name.lower();suf=pathlib.Path(n).suffix;m=META.get(p,{})
 why=None;kind=m.get('kind','unknown')
 if n.endswith(('.h5','.hdf5','.h5.zst','.hdf5.zst')):why='retired_recording_or_numeric_payload_outside_all_retained_pools'
 elif n.endswith(('.pt','.pth','.pt.zst','.pth.zst')) and s['size']>65536:why='retired_feature' if kind=='frozen_visual_features' else ('retired_DP_nominal_or_derived_tensor' if '/nominal/' in p or '/state_data/' in p else 'retired_checkpoint_optimizer_or_tensor')
 elif suf in ('.npz','.npy'):why='retired_derived_input_or_trace_array'
 elif suf in media and '/assets/' not in p:why='cold_exported_media'
 elif (n.endswith(('.partial','.tmp')) or '.partial.' in n) and s['size']>65536:why='retired_partial'
 if why:
  row=dict(path=p,run=runof(p),kind=kind,reason=why,device=s['device'],inode=s['inode'],nlink=s['nlink'],logical_bytes=s['size'],allocated_bytes=s['allocated'],mtime_ns=s['mtime_ns'],seed=m.get('seed','unknown'),episode=m.get('episode','unknown'),outcome=m.get('outcome','unknown'),admission=m.get('admission','unknown'),generated_time=m.get('generated_time','unknown'),generation_source=m.get('generation_source','unknown'),evidence_policy='result/configuration/seed/termination JSON and CSV remain in place; round2 case_results.csv.gz + hdf5 metadata inventory')
  plan.append(row);byrun[row['run']]['allocated_bytes']+=s['allocated'];byrun[row['run']]['paths']+=1
runorder={x['run']:i for i,x in enumerate(json.load(open(W/'before.json'))['largest_runs'])}
plan.sort(key=lambda x:(runorder.get(x['run'],9999),-x['allocated_bytes'],x['path']))
with (W/'delete_plan.jsonl').open('w') as f:
 for a in plan:f.write(json.dumps(a,ensure_ascii=False)+'\n')
# Per-case compact evidence remains at original path; additionally export searchable scalar rows.
results=[]
for p,s in B.items():
 if not p.startswith('outputs/visuotactile/run/') or not p.endswith(('result.json','summary.json','final_decision.json','closure.json')) or s['size']>8388608:continue
 q=R/p
 if not q.exists():continue
 try:
  obj=json.load(open(q));flat={k:v for k,v in obj.items() if isinstance(v,(str,int,float,bool)) or v is None} if isinstance(obj,dict) else {}
  results.append(dict(path=p,run=runof(p),sha256=hashlib.sha256(q.read_bytes()).hexdigest(),fields=flat))
 except (ValueError,OSError):pass
with gzip.open(W/'case_results.jsonl.gz','wt') as f:
 for a in results:f.write(json.dumps(a,ensure_ascii=False)+'\n')
with gzip.open(W/'case_results.csv.gz','wt') as f:
 w=csv.writer(f);w.writerow(['run','path','sha256','scalar_fields_json'])
 for a in results:w.writerow([a['run'],a['path'],a['sha256'],json.dumps(a['fields'],ensure_ascii=False)])
summary=dict(as_of=now(),protected_paths=len(keep),protected_unique_inodes=len(protected_inodes),datasets=datasets,features=collections.Counter(a['decision'] for a in features),feature_bytes={d:sum(a['allocated_bytes'] for a in features if a['decision']==d) for d in set(a['decision'] for a in features)},plan_paths=len(plan),plan_allocated_before_hardlinks=sum(x['allocated_bytes'] for x in plan),largest_retirement_groups=[dict(run=k,**v) for k,v in sorted(byrun.items(),key=lambda kv:kv[1]['allocated_bytes'],reverse=True)],case_receipts_exported=len(results),missing_dependencies=missing)
dump('plan_summary.json',summary);dump('keep_paths.json',dict(keep));print(json.dumps(summary,ensure_ascii=False)[:13000])
legacy.close()
