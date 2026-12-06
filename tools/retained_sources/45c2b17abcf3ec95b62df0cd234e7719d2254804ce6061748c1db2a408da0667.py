from round2 import *
import zipfile
c=sqlite3.connect(W/'snapshot.sqlite');c.row_factory=sqlite3.Row
before={a['path']:dict(a) for a in c.execute('select * from before')};c.close()
keep=json.load(open(W/'keep_paths.json'));keepkeys={(before[p]['device'],before[p]['inode']) for p in keep if p in before}
legacy=sqlite3.connect(O/'inventory.sqlite');legacy.row_factory=sqlite3.Row
meta={a['path']:dict(a) for a in legacy.execute('select path,kind,seed,outcome from files')};legacy.close()
plan=[];zip_members=[]
for p,b in before.items():
 if p in keep or (b['device'],b['inode']) in keepkeys or not stat.S_ISREG(b['mode']):continue
 q=R/p
 if not q.exists():continue
 scope=p.startswith(('outputs/visuotactile/native_dp_v2/','outputs/visuotactile/data/tight_dagger_pool/'))
 archive=p.startswith('outputs/visuotactile/run/tight_fresh_20261116_03/closed_grasp_archives/') and p.endswith('.zip')
 heavy=p.endswith(('.pt','.pth','.pt.zst','.h5','.h5.zst','.hdf5','.npz','.npy','.partial','.tmp')) and b['size']>65536
 if (scope and heavy) or archive:
  m=meta.get(p,{});a=dict(path=p,run=runof(p),kind=m.get('kind','unknown'),seed=m.get('seed','unknown'),outcome=m.get('outcome','unknown'),device=b['device'],inode=b['inode'],logical_bytes=b['size'],allocated_bytes=b['allocated'],mtime_ns=b['mtime_ns'],reason='retired_closed_grasp_derived_archive' if archive else 'retired_pre_10cm_native_or_old_formal_DAgger_pool_no_current_consumer')
  plan.append(a)
  if archive:
   with zipfile.ZipFile(q) as z:
    for i in z.infolist():zip_members.append(dict(archive=p,member=i.filename,logical_bytes=i.file_size,compressed_bytes=i.compress_size,crc32=i.CRC))
dump('extra_retirement_plan.json',plan);dump('closed_grasp_archive_members.json',zip_members)
# Exact metadata and current future/feature paths again gate this additional batch.
_,opened=processes();openkeys={(x['device'],x['inode']) for x in opened}
rows=[]
for a in plan:
 p=R/a['path'];s=p.lstat()
 assert (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)==(a['device'],a['inode'],a['logical_bytes'],a['mtime_ns'])
 assert (s.st_dev,s.st_ino) not in openkeys
 row=dict(a,action='deleted',round='round2',deleted_at=now(),nlink_before=s.st_nlink,freed_allocated_bytes=s.st_blocks*512 if s.st_nlink==1 else 0,allocated_bytes=s.st_blocks*512)
 p.unlink();rows.append(row)
 with (W/'deletions.jsonl').open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
with (O/'deletions.csv').open('a') as f:
 w=csv.writer(f)
 for a in rows:w.writerow([a['path'],'deleted',a['device'],a['inode'],a['nlink_before'],a['logical_bytes'],a['allocated_bytes'],a['freed_allocated_bytes'],'','',a['seed'],'round2:'+a['reason']])
c=sqlite3.connect(O/'inventory.sqlite',timeout=60)
for a in rows:
 c.execute('insert into cleanup_round2 values(?,?,?,?,?,?,?,?,?,?,?,?,?)',tuple(a[k] for k in ['path','deleted_at','reason','device','inode','nlink_before','logical_bytes','allocated_bytes','freed_allocated_bytes','run','kind','seed','outcome']))
 c.execute("update files set action='deleted',protected=0,reason=? where path=?",('round2:'+a['reason'],a['path']))
# Correct first-round misclassification:407 tiny JSON tombstones were not feature tensors.
c.execute("update files set kind='feature_retirement_receipt' where kind='frozen_visual_features' and path like '%.json'")
c.commit();c.close()
dump('extra_retirement_result.json',dict(as_of=now(),paths=len(rows),freed_allocated_bytes=sum(a['freed_allocated_bytes'] for a in rows),logical_bytes=sum(a['logical_bytes'] for a in rows),zip_members=len(zip_members),evidence='All original JSON/config/result/seed/summary files stay in place; six ZIP central directories exported; no future972/current261/registered model intersection'))
print(json.dumps(json.load(open(W/'extra_retirement_result.json'))))
