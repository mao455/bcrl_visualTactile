from round2 import *
assert (W/'case_results.jsonl.gz').exists()
plan=[json.loads(l) for l in open(W/'delete_plan.jsonl')];keep=json.load(open(W/'keep_paths.json'))
assert not set(x['path'] for x in plan)&set(keep)
assert not (W/'deletions.jsonl').exists(), 'Never blindly repeat deletion'
# Cross-check every current feature source and every planned HDF5 against already audited metadata.
headers={}
with gzip.open(O/'hdf5_headers.jsonl.gz','rt') as f:
 for l in f:
  d=json.loads(l);headers[d['path']]=d
hplan=[]
for a in plan:
 if '.h5' in a['path'] or '.hdf5' in a['path']:
  h=headers.get(a['path'],{})
  hplan.append(dict(path=a['path'],use=h.get('use','unknown'),seed=h.get('seed',a['seed']),outcome=h.get('outcome',a['outcome']),termination=h.get('termination','unknown'),takeover_tick=h.get('takeover_tick','unknown'),result_path=h.get('result_path','unknown'),header_check=h.get('header_check','unknown'),generation_source=h.get('generation_source','unknown'),retirement_reason=a['reason']))
dump('retired_hdf5_case_evidence.json',hplan)
# Compact JSON/CSV remain in situ; no trial is removed from the historical denominators.
original=json.load(open(O/'original400_check.json'))
for a in original['checks']:
 s=(R/a['path']).stat();assert s.st_size==a['expected_size'],a['path']
for a in json.load(open(W/'feature_audit.json')):
 if a['decision']=='retain':
  s=(R/a['path']).stat();assert (s.st_dev,s.st_ino,s.st_size)==(a['device'],a['inode'],a['logical_bytes']),a['path']
summary=collections.Counter();groups=collections.defaultdict(collections.Counter);previous=None;openkeys=set();skipped=[]
with (W/'deletions.jsonl').open('w',buffering=1) as log:
 for a in plan:
  p=R/a['path'];run=a['run']
  if run!=previous:
   if previous:print(json.dumps(dict(run=previous,**groups[previous])),flush=True)
   processes_now,opened=processes();openkeys={(x['device'],x['inode']) for x in opened};previous=run
  try:s=p.lstat()
  except FileNotFoundError:
   skipped.append(dict(path=a['path'],reason='concurrent_missing_not_attributed'));continue
  if not stat.S_ISREG(s.st_mode) or (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)!=(a['device'],a['inode'],a['logical_bytes'],a['mtime_ns']):
   skipped.append(dict(path=a['path'],reason='concurrent_identity_size_or_mtime_changed'));continue
  if (s.st_dev,s.st_ino) in openkeys:
   skipped.append(dict(path=a['path'],reason='open_by_process'));continue
  assert p.is_relative_to(RUN) and ACTIVE not in a['path']
  row=dict(a,action='deleted',deleted_at=now(),nlink_before=s.st_nlink,freed_allocated_bytes=s.st_blocks*512 if s.st_nlink==1 else 0,allocated_bytes=s.st_blocks*512,round='round2')
  # Plan is already reviewable and user authorized permanent retirement; this is the only mutation.
  p.unlink();assert not p.exists();log.write(json.dumps(row,ensure_ascii=False)+'\n')
  summary['paths']+=1;summary['logical_bytes']+=s.st_size;summary['freed_allocated_bytes']+=row['freed_allocated_bytes'];summary['hardlink_aliases_with_no_release']+=int(s.st_nlink>1)
  groups[run]['paths']+=1;groups[run]['freed_allocated_bytes']+=row['freed_allocated_bytes']
 if previous:print(json.dumps(dict(run=previous,**groups[previous])),flush=True)
dump('skipped.json',skipped);dump('cleanup_result.json',dict(as_of=now(),**summary,GiB=summary['freed_allocated_bytes']/G,groups=[dict(run=k,**v) for k,v in groups.items()],skipped=len(skipped),df=df(),method='Allocated blocks from lstat immediately before unlink; last-hardlink events only; no open inode deleted; all retained pools checked. Directory-block reclamation and external concurrent actions excluded.'))
# Append existing deletion ledger preserving its public schema.
with (O/'deletions.csv').open('a') as f:
 w=csv.writer(f)
 for line in open(W/'deletions.jsonl'):
  a=json.loads(line);w.writerow([a['path'],a['action'],a['device'],a['inode'],a['nlink_before'],a['logical_bytes'],a['allocated_bytes'],a['freed_allocated_bytes'],'','',a['seed'],'round2:'+a['reason']])
# One sqlite writer, retain all original metadata; add round2 action and reason ledger.
c=sqlite3.connect(O/'inventory.sqlite',timeout=60)
c.execute('create table if not exists cleanup_round2(path text primary key,deleted_at text,reason text,device int,inode int,nlink_before int,logical_bytes int,allocated_bytes int,freed_allocated_bytes int,run text,kind text,seed text,outcome text)')
for line in open(W/'deletions.jsonl'):
 a=json.loads(line)
 c.execute('insert into cleanup_round2 values(?,?,?,?,?,?,?,?,?,?,?,?,?)',tuple(a[k] for k in ['path','deleted_at','reason','device','inode','nlink_before','logical_bytes','allocated_bytes','freed_allocated_bytes','run','kind','seed','outcome']))
 c.execute("update files set action='deleted',protected=0,reason=? where path=?",('round2:'+a['reason'],a['path']))
c.commit();c.close();print(json.dumps(dict(summary),ensure_ascii=False),flush=True)
