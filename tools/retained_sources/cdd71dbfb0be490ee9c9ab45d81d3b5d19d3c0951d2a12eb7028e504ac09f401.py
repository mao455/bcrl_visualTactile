from round2 import *
c=sqlite3.connect(W/'snapshot.sqlite');c.row_factory=sqlite3.Row;before={x['path']:dict(x) for x in c.execute('select * from before')};c.close()
issues=[];checked=collections.Counter();poolraw={};features={}
def check(path,category,expected_size=None):
 p=pathlib.Path(path)
 if not p.is_absolute():p=R/p
 try:
  q=p.resolve(strict=True);s=q.stat();a=before.get(rel(q))
  if expected_size is not None and s.st_size!=expected_size:issues.append(dict(category=category,path=str(p),issue='expected_size_differs'))
  if a and (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)!=(a['device'],a['inode'],a['size'],a['mtime_ns']):issues.append(dict(category=category,path=str(p),issue='baseline_identity_size_mtime_differs'))
  checked[category]+=1;return q,s
 except OSError as e:issues.append(dict(category=category,path=str(p),issue=str(e)));return None,None
for e in json.load(open(O/'original400_check.json'))['checks']:check(e['path'],'original400',e['expected_size'])
for role in 'AB':
 base=AR/'learning'/role;data=json.load(open(base/'state_data/data.json'));index=json.load(open(base/'cache_index.json'))
 for ident,e in data['entries'].items():
  q,s=check(e['path'],'current_pool_raw');poolraw[str(q)]=s.st_blocks*512 if s else 0
  q,s=check(base/'state_data/perception'/(ident+'.pt'),'current_pool_features');features[str(q)]=s.st_blocks*512 if s else 0
  if str(q)!=str(pathlib.Path(index['entries'][ident]['path']).resolve()):issues.append(dict(identity=ident,issue='index_alias_differs'))
 check(base/'state_data/numeric.pt','full_prefix_numeric')
 check(base/'state_data/statistics.pt','frozen_affine')
 for n in ['last.pt','best.pt','deployment.json']:check(base/'training'/n,'completed_DP_recovery')
for e in json.load(open(W/'retained_models.json')):check(e['path'],'published_baseline_or_pending_hash_gate')
registration=json.load(open(DIAG/'BACKEND_RECOVERY08_REGISTRATION.json'))
for identity,e in registration['preserved_cache']['episodes'].items():check(AR/'learning/A/backend/A/nominal'/(identity+'.pt'),'pending08_preserved_nominal',e['size_bytes'])
source=json.load(open(W/'source_before.json'));source_diffs=[]
for a in source['sources']:
 p=R/a['path'];s=p.stat();h=hashlib.sha256(p.read_bytes()).hexdigest()
 if (h,s.st_dev,s.st_ino)!=(a['sha256'],a['device'],a['inode']):source_diffs.append(a['path'])
currenthead=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip();currentbranch=subprocess.check_output(['git','branch','--show-current'],text=True).strip()
assert currenthead==source['head'] and currentbranch==source['branch']
pr,fd=processes();dump('verification_processes.json',dict(as_of=now(),processes=pr,open_project_files=fd))
# Keep full status receipts and log paths; report stopped failures and inactive08 candidly.
status={}
for folder in ['driver_main_recovery05','driver_backend_recovery07']:
 p=DIAG/folder/'status.json';status[folder]=json.load(open(p))
status['recovery08']=dict(activated=registration['activated'],owner_exists=(AR/'owners/backend_recovery08').exists(),driver_exists=(DIAG/'driver_backend_recovery08').exists(),preflight=json.load(open(DIAG/'BACKEND_RECOVERY08_FINAL_PREFLIGHT10.json')))
progress={}
for role in 'AB':
 for name in ['progress.json','deployment.json','selected.json']:
  p=AR/'learning'/role/'training'/name
  if p.exists():progress[role+'_'+name]=json.load(open(p))
dump('training_status.json',dict(as_of=now(),statuses=status,progress=progress,live_tight_processes=[p for p in pr if 'tight_' in p['command']],cleanup_did_not_restart=True,limitation='Frontend completed60/10200; main06 and recovery07 failed/stopped;08 prepared not activated. No claim of normal whole-cycle completion.'))
record=dict(as_of=now(),issues=issues,checks=dict(checked),original400=400,current_raw_unique=len(poolraw),current_raw_allocated_bytes=sum(poolraw.values()),current_frozen_features_unique=len(features),current_features_allocated_bytes=sum(features.values()),source_files_checked=len(source['sources']),source_differences=source_diffs,head=currenthead,branch=currentbranch,scope='Existence, original400 expected sizes, lstat inode/size/mtime and current source full SHA; no new HDF5 or tensor payload hash/GPU operation')
dump('retention_verification.json',record);print(json.dumps(record));assert not issues and not source_diffs
