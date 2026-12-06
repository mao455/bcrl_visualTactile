"""Reconcile observed changes without attributing concurrent jobs' writes/deletions."""
import os,pathlib,sqlite3,json,csv,gzip,stat,time,collections,datetime
os.nice(15)
R=pathlib.Path('/home/CNS2025331827/docs/bc+rl_RSS');O=R/'outputs/maintenance_20261123';c=sqlite3.connect(O/'inventory.sqlite',timeout=60);c.row_factory=sqlite3.Row
# First reconcile our durable operation logs; no new deletion here.
deleted={}
for name in ('media_deletions.jsonl','failed_payload_deletions.jsonl','checkpoint_deletions.jsonl'):
 p=O/name
 if not p.exists():continue
 for line in p.read_text().splitlines():
  d=json.loads(line)
  if d.get('action','').startswith('deleted') or d.get('action')=='deleted':deleted[d['path']]=d
for path,d in deleted.items():c.execute("update files set action='deleted',reason=? where path=?",(d.get('reason','reviewed cold derivative'),path))
c.commit()
# Snapshot currently remaining original paths. Active/replaced/new files are recorded separately.
changes=[];regular={};groups=collections.defaultdict(lambda:dict(paths=0,unique_files=0,logical_bytes=0,allocated_bytes=0,episodes=set()));dirs=collections.Counter();baseline=list(c.execute('select * from files'))
for row in baseline:
 p=R/row['path']
 try:s=p.lstat()
 except OSError:
  if row['path'] not in deleted:changes.append(dict(path=row['path'],change='missing_by_concurrent_job_or_preexisting_race',attributed_freed_bytes=0))
  continue
 if row['path'] in deleted:raise AssertionError('Deleted path reappeared '+row['path'])
 if (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)!=(row['device'],row['inode'],row['logical_bytes'],row['mtime_ns']):changes.append(dict(path=row['path'],change='changed_or_replaced_by_live_job',old_inode=row['inode'],new_inode=s.st_ino,attributed_freed_bytes=0))
 if not stat.S_ISREG(s.st_mode):continue
 key=(s.st_dev,s.st_ino);g=groups[(row['kind'],row['outcome'])];g['paths']+=1
 if key in regular:continue
 regular[key]=row['path'];g['unique_files']+=1;g['logical_bytes']+=s.st_size;g['allocated_bytes']+=s.st_blocks*512
 if row['episode']!='unknown':g['episodes'].add((row['run'],row['episode']))
 parts=p.relative_to(R).parts
 for n in range(1,min(6,len(parts))):dirs['/'.join(parts[:n])]+=s.st_blocks*512
with (O/'concurrent_changes.jsonl').open('w') as f:
 for d in changes:f.write(json.dumps(d)+'\n')
# Ledger remains a baseline with explicit action/change columns, rather than silently rewriting history.
with gzip.open(O/'files.csv.gz','wt',newline='') as f:
 cur=c.execute('select f.*, (select count(*) from refs r where r.target=f.path) reference_count, (select min(g.path) from files g where g.device=f.device and g.inode=f.inode) inode_canonical_path from files f order by path');w=csv.writer(f);w.writerow([x[0] for x in cur.description]);w.writerows(cur)
with gzip.open(O/'references.csv.gz','wt',newline='') as f:
 w=csv.writer(f);w.writerow(['referrer','target','field']);w.writerows(c.execute('select referrer,target,field from refs order by target'))
with (O/'deletions.csv').open('w',newline='') as f:
 fields=['path','action','device','inode','nlink_before','logical_bytes','allocated_bytes','freed_allocated_bytes','sha256','recorded_sha256','seed','reason'];w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(deleted.values())
# Last-link events already account for multiple aliases exactly once. Open inodes were excluded before unlink.
freed=sum(d.get('freed_allocated_bytes',0) for d in deleted.values());fs=os.statvfs(R);before=json.loads((O/'baseline.json').read_text())
result=dict(timezone='Asia/Shanghai UTC+08:00',as_of=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),baseline_paths=len(baseline),remaining_baseline_regular_unique_inodes=len(regular),remaining_baseline_logical_bytes=sum(g['logical_bytes'] for g in groups.values()),remaining_baseline_allocated_bytes=sum(g['allocated_bytes'] for g in groups.values()),groups=[dict(kind=k[0],outcome=k[1],**{a:(len(b) if a=='episodes' else b) for a,b in v.items()}) for k,v in groups.items()],largest_directories=dirs.most_common(40),deleted_paths=len(deleted),deleted_unique_inodes=len({(d['device'],d['inode']) for d in deleted.values()}),deleted_logical_bytes=sum(d['logical_bytes'] for d in deleted.values()),attributable_freed_allocated_bytes=freed,attributable_freed_GiB=freed/2**30,filesystem_before=before['disk'],filesystem_after=dict(size=fs.f_blocks*fs.f_frsize,free=fs.f_bfree*fs.f_frsize,available=fs.f_bavail*fs.f_frsize),concurrent_changed_or_missing_paths=len(changes),concurrent_deletions_attributed=0,old_20261119_85988GiB_attributed=0,scope='Original baseline paths; current job creates/replaces files during audit. Source isolated checkout and maintenance artifacts are accounted separately; no whole-machine cleanup.')
(O/'final_summary.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k not in ('groups','largest_directories')},indent=2));c.close()
