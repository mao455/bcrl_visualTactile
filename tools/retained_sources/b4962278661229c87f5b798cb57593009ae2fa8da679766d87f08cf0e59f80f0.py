"""Only byteidentical closed parent last checkpoints; keep every path and SHA."""
import hashlib,json,os,time
from pathlib import Path
import archive_historical_numeric as base
import leased_numeric_archive as lease
P=Path(__file__).resolve().parent
R=base.ROOT
OUT=P/'dedup_closed_parents06.json'
if OUT.exists():raise FileExistsError(OUT)
external=base.make_external_checker(P/'resource_watch_v4.py')
control=lease.Control(float(base.read(R/'session.json')['deadline']),P/'STOP_PARENT_DEDUP',rate=16<<20,external_check=external)
ages=base.read(R/'actual_parent_ages.json')
rows=[]
for role in 'AB':
 d=R/'common180_parents'/role/'training';a=d/'best.pt';b=d/'last.pt'
 deploy=base.read(d/'deployment.json')
 assert deploy['epoch']==60 and deploy['selection']=='preregistered_epoch60_only'
 assert (d/'finished.json').is_file()
 before_a=a.stat();before_b=b.stat()
 assert before_a.st_size==before_b.st_size and before_a.st_ino!=before_b.st_ino
 h=hashlib.sha256()
 with a.open('rb') as fa,b.open('rb') as fb:
  while True:
   control.check();x=fa.read(1<<20);y=fb.read(1<<20);assert x==y
   if not x:break
   h.update(x);control.account(len(x)+len(y))
 assert h.hexdigest()==deploy['checkpoint_sha256']
 for path,before in ((a,before_a),(b,before_b)):
  after=path.stat();assert (after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns)==(before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)
 external()
 tmp=d/('last.pt.dedup-'+str(time.time_ns()))
 os.link(a,tmp);os.replace(tmp,b);base.fsync_dir(d)
 assert a.stat().st_ino==b.stat().st_ino and a.stat().st_size==before_b.st_size
 rows.append(dict(role=role,retained=str(a),deduplicated=str(b),sha256=h.hexdigest(),bytes=before_b.st_size,previous_inode=before_b.st_ino,inode=a.stat().st_ino,prior_nlink=before_b.st_nlink,potential_reclaimed_allocated_bytes=before_b.st_blocks*512 if before_b.st_nlink==1 else 0,utc=time.time()))
 base.durable_json(P/('dedup_closed_parent_'+role+'06.json'),rows[-1])
base.durable_json(OUT,dict(status='completed',rows=rows,unchanged_paths_and_bytes=True,only_closed_epoch60_parents=True,rate_accounted_IO_bytes_s=16<<20,utc=time.time(),limitation='Allocation may remain while an old descriptor is open; no in-place writes are authorized to immutable parents. Future trainer saves use atomic replacement.'))
