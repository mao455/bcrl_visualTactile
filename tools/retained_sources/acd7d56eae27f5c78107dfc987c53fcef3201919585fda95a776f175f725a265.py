"""Delete explicitly rejected closed DAgger captures; preserve full numeric traces."""
import pathlib,json,os,time,sqlite3,collections
R=pathlib.Path('/home/CNS2025331827/docs/bc+rl_RSS');O=R/'outputs/maintenance_20261123';os.nice(15)
review=json.loads((O/'failed_payload_review.json').read_text());C=sqlite3.connect(O/'inventory.sqlite',timeout=60);C.row_factory=sqlite3.Row
if (O/'failed_payload_deletions.jsonl').exists():raise FileExistsError('Preserve previous attempt')
# A separate live archiver owns numeric.h5 paths. Those files are never deleted here.
open_inodes=set()
for fd in pathlib.Path('/proc').glob('[0-9]*/fd/*'):
 try:s=fd.stat();open_inodes.add((s.st_dev,s.st_ino))
 except OSError:pass
plan=[];blocked=[]
for item in review['selected']:
 p=R/item['path'];row=C.execute('select * from files where path=?',(item['path'],)).fetchone()
 try:
  s=p.lstat();r=json.loads((R/item['result_path']).read_text());capture=r.get('dataset_capture',{})
  if not row or row['protected'] or (s.st_dev,s.st_ino) in open_inodes:raise ValueError('protected or open')
  if (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)!=(row['device'],row['inode'],row['logical_bytes'],row['mtime_ns']):raise ValueError('identity changed')
  if capture.get('accepted_success') is not False or r.get('success') is not False or r.get('software_complete') is not True or r.get('split')!='train':raise ValueError('explicit rejected complete train capture required')
  # Existing finalized archives can move the numeric file while retaining its bytes.
  parent=p.parent.parent;numeric=next((q for q in (parent/'numeric.h5',parent/'numeric.h5.zst') if q.exists()),None)
  if numeric is None or not (parent/'trace.npz').exists():raise ValueError('need complete numeric plus trace')
  forbidden=[x[0] for x in C.execute('select referrer from refs where target=?',(item['path'],)) if x[0].endswith('/state_data/data.json')]
  if forbidden:raise ValueError('manifest admission exists')
  item.update(device=s.st_dev,inode=s.st_ino,nlink=s.st_nlink,allocated_bytes=s.st_blocks*512,mtime_ns=s.st_mtime_ns,recorded_capture_sha256=capture.get('sha256','unknown'),numeric=str(numeric.relative_to(R)),trace=str((parent/'trace.npz').relative_to(R)),result_sha256=__import__('hashlib').sha256((R/item['result_path']).read_bytes()).hexdigest(),reason='closed adaptive DAgger failure; accepted_success=false; absent from every found state_data manifest; full numeric/trace/result retained; no current/recovery/test input')
  plan.append(item)
 except (OSError,ValueError) as e:blocked.append(dict(path=item['path'],missing=str(e)))
(O/'failed_payload_delete_plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2));(O/'failed_payload_blocked.json').write_text(json.dumps(blocked,indent=2))
fs=os.statvfs(R);before=fs.f_bavail*fs.f_frsize;done=[]
with (O/'failed_payload_deletions.jsonl').open('w') as log:
 for d in plan:
  p=R/d['path'];s=p.lstat()
  assert (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)==(d['device'],d['inode'],d['bytes'],d['mtime_ns'])
  assert (R/d['numeric']).exists() and (R/d['trace']).exists() and (R/d['result_path']).exists()
  p.unlink();amount=s.st_blocks*512 if s.st_nlink==1 else 0
  entry=dict(path=d['path'],action='deleted_rejected_raw_payload',device=s.st_dev,inode=s.st_ino,nlink_before=s.st_nlink,logical_bytes=s.st_size,allocated_bytes=s.st_blocks*512,freed_allocated_bytes=amount,result=d['result_path'],numeric=d['numeric'],trace=d['trace'],seed=d['seed'],reason=d['reason'],recorded_sha256=d['recorded_capture_sha256'],sha256_freshly_recomputed=False,utc=time.time());log.write(json.dumps(entry,ensure_ascii=False)+'\n');log.flush();done.append(entry)
  C.execute("update files set action='deleted',reason=? where path=?",(d['reason'],d['path']))
 C.commit();os.fsync(log.fileno())
fs=os.statvfs(R);summary=dict(paths=len(done),unique_inodes=len({(d['device'],d['inode']) for d in done}),logical_bytes=sum(d['logical_bytes'] for d in done),attributable_freed_allocated_bytes=sum(d['freed_allocated_bytes'] for d in done),available_before_bytes=before,available_after_bytes=fs.f_bavail*fs.f_frsize,blocked=blocked,admitted_trajectories_deleted=0,numeric_or_denominators_deleted=0,valid_holdout_deleted=0,original400_deleted=0,old_release_excluded=True)
(O/'failed_payload_cleanup_result.json').write_text(json.dumps(summary,indent=2));print(summary)
