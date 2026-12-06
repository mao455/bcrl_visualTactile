import os,pathlib,sqlite3,json,hashlib,time,collections
os.nice(15)
R=pathlib.Path('/home/CNS2025331827/docs/bc+rl_RSS');O=R/'outputs/maintenance_20261123';C=sqlite3.connect(O/'inventory.sqlite');C.row_factory=sqlite3.Row
if (O/'media_deletions.jsonl').exists():raise FileExistsError('No implicit repeat')
open_inodes=set()
for p in pathlib.Path('/proc').glob('[0-9]*/fd/*'):
 try:s=p.stat();open_inodes.add((s.st_dev,s.st_ino))
 except OSError:pass
rows=C.execute("select * from files where protected=0 and kind='exported_media' and path like 'outputs/visuotactile/run/%'").fetchall();plan=[];blocked=[]
for row in rows:
 d=dict(row);p=R/d['path'];proof=[]
 if any(x in p.parts for x in ('frames','images','perception','assets','input','inputs')):blocked.append(dict(path=d['path'],missing='image input/export role requires manual proof'));continue
 try:
  s=p.lstat()
  if p.is_symlink() or (s.st_dev,s.st_ino) in open_inodes or (s.st_ino,s.st_dev,s.st_size,s.st_mtime_ns)!=(d['inode'],d['device'],d['logical_bytes'],d['mtime_ns']):raise ValueError('changed/symlink/open inode')
  parent=p.parent
  for depth in range(4):
   for q in parent.iterdir():
    if q.is_file() and (q.suffix in ('.csv','.jsonl','.npz','.npy','.h5') or q.name.endswith('.h5.zst') or q.name in ('result.json','progress.json','selected.json','metrics.json','summary.json','evaluation_summary.json')):proof.append(str(q.relative_to(R)))
   if proof:break
   if parent.name==d['run']:break
   parent=parent.parent
  if not proof:blocked.append(dict(path=d['path'],missing='nearby retained numeric/denominator receipt'));continue
  h=hashlib.sha256()
  with p.open('rb') as f:
   for b in iter(lambda:f.read(1<<20),b''):h.update(b)
  d.update(sha256=h.hexdigest(),proof=proof,reason='cold standalone viewing/plot derivative; numerical records and results retained; not an asset or model input');plan.append(d)
 except (OSError,ValueError) as e:blocked.append(dict(path=d['path'],missing=str(e)))
(O/'media_delete_plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2));(O/'media_blocked.json').write_text(json.dumps(blocked,ensure_ascii=False,indent=2))
fs=os.statvfs(R);before=fs.f_bavail*fs.f_frsize;freed=0;done=[]
with (O/'media_deletions.jsonl').open('w') as log:
 for d in plan:
  p=R/d['path']
  try:
   s=p.lstat()
   if (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)!=(d['device'],d['inode'],d['logical_bytes'],d['mtime_ns']):raise ValueError('identity changed before unlink')
   # Prove every result/numeric path used for admission still exists.
   if not all((R/q).exists() for q in d['proof']):raise ValueError('retained proof disappeared')
   p.unlink();amount=s.st_blocks*512 if s.st_nlink==1 else 0;freed+=amount
   result=dict(path=d['path'],run=d['run'],episode=d['episode'],action='deleted',reason=d['reason'],sha256=d['sha256'],device=s.st_dev,inode=s.st_ino,nlink_before=s.st_nlink,logical_bytes=s.st_size,allocated_bytes=s.st_blocks*512,freed_allocated_bytes=amount,retained_numeric_and_result=d['proof'],utc=time.time());done.append(result);log.write(json.dumps(result,ensure_ascii=False)+'\n')
   C.execute("update files set action='deleted',reason=?,sha256=? where path=?",(d['reason'],d['sha256'],d['path']))
  except (OSError,ValueError) as e:log.write(json.dumps(dict(path=d['path'],action='skipped',error=repr(e)))+'\n')
  if len(done)%32==0:log.flush();C.commit()
 C.commit();log.flush();os.fsync(log.fileno())
fs=os.statvfs(R);summary=dict(deleted_paths=len(done),blocked=len(blocked),logical_bytes=sum(d['logical_bytes'] for d in done),attributable_freed_allocated_bytes=freed,available_before_bytes=before,available_after_bytes=fs.f_bavail*fs.f_frsize,concurrent_archiver_and_training=True,whole_runs_removed=False,raw_payloads_removed=0,old_20261119_85988GiB_excluded=True)
(O/'media_cleanup_result.json').write_text(json.dumps(summary,indent=2));print(summary);C.close()
