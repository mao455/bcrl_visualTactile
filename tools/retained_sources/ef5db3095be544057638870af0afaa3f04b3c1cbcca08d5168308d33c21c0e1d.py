import pathlib,sqlite3,hashlib,json,collections,os
os.nice(15)
R=pathlib.Path('/home/CNS2025331827/docs/bc+rl_RSS');O=R/'outputs/maintenance_20261123';c=sqlite3.connect(O/'inventory.sqlite');c.row_factory=sqlite3.Row
sizes=[582385643,582379947,291141911];groups=[]
for size in sizes:
 rows=c.execute('select * from files where logical_bytes=? and action!=?',(size,'deleted')).fetchall();found=[]
 for row in rows:
  d=dict(row);p=R/d['path'];h=hashlib.sha256()
  with p.open('rb') as f:
   for b in iter(lambda:f.read(1<<20),b''):h.update(b)
  d['sha256']=h.hexdigest();found.append({k:d[k] for k in ('path','logical_bytes','device','inode','nlink','sha256')})
 byhash=collections.defaultdict(list)
 for d in found:byhash[d['sha256']].append(d)
 groups.append(dict(bytes=size,files=found,equal_content=[v for v in byhash.values() if len(v)>1],different_content_kept=len(byhash)>1))
(O/'duplicate_full_sha_review.json').write_text(json.dumps(groups,indent=2));print(json.dumps(groups,indent=2)[:3500]);c.close()
