import pathlib,json,os,time
R=pathlib.Path('/home/CNS2025331827/docs/bc+rl_RSS');O=R/'outputs/maintenance_20261123';os.nice(15)
plan=json.loads((O/'media_delete_plan.json').read_text());logpath=O/'media_deletions.jsonl';done={}
if logpath.exists():
 for line in logpath.read_text().splitlines():
  d=json.loads(line)
  if d.get('action')=='deleted':done[d['path']]=d
before=os.statvfs(R);available=before.f_bavail*before.f_frsize;skips=[]
with logpath.open('a') as log:
 for d in plan:
  if d['path'] in done:continue
  p=R/d['path']
  try:
   s=p.lstat()
   if (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)!=(d['device'],d['inode'],d['logical_bytes'],d['mtime_ns']):raise ValueError('identity changed')
   if not all((R/q).exists() for q in d['proof']):raise ValueError('numeric proof missing')
   p.unlink();amount=s.st_blocks*512 if s.st_nlink==1 else 0
   record=dict(path=d['path'],run=d['run'],episode=d['episode'],action='deleted',reason=d['reason'],sha256=d['sha256'],device=s.st_dev,inode=s.st_ino,nlink_before=s.st_nlink,logical_bytes=s.st_size,allocated_bytes=s.st_blocks*512,freed_allocated_bytes=amount,retained_numeric_and_result=d['proof'],utc=time.time());done[d['path']]=record;log.write(json.dumps(record,ensure_ascii=False)+'\n')
  except (OSError,ValueError) as e:skips.append(dict(path=d['path'],reason=repr(e)))
  if len(done)%32==0:log.flush()
 log.flush();os.fsync(log.fileno())
fs=os.statvfs(R);result=dict(deleted_paths=len(done),blocked=len(json.loads((O/'media_blocked.json').read_text())),skips=skips,logical_bytes=sum(x['logical_bytes'] for x in done.values()),attributable_freed_allocated_bytes=sum(x['freed_allocated_bytes'] for x in done.values()),recovery_available_before_bytes=available,available_after_bytes=fs.f_bavail*fs.f_frsize,concurrent_archiver_and_training=True,whole_runs_removed=False,old_20261119_release_excluded=True,recovery='one unlink was logged before SQLite writer contention; resume uses immutable plan and JSONL, no further DB mutation')
(O/'media_cleanup_result.json').write_text(json.dumps(result,indent=2));print(result)
