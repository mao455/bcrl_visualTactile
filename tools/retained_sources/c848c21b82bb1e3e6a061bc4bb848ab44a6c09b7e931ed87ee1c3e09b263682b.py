import sqlite3,pathlib,json,time,collections,os
os.nice(15)
r=pathlib.Path('/home/CNS2025331827/docs/bc+rl_RSS');o=r/'outputs/maintenance_20261123'
c=sqlite3.connect(o/'inventory.sqlite',timeout=60);c.execute('pragma case_sensitive_like=ON')
q=collections.deque(x[0] for x in c.execute('select path from files where protected=1'));seen=set();dirs=set();start=time.time()
while q:
 p=q.popleft()
 if p in seen:continue
 seen.add(p)
 for (t,) in c.execute('select target from refs where referrer=?',(p,)).fetchall():
  if (r/t).is_dir():
   if t in dirs or t in ('outputs','outputs/visuotactile','outputs/visuotactile/run','tools','visuotactile','configs','research_docs','outputs/diagnostics'):continue
   dirs.add(t);matches=c.execute('select path from files where path>=? and path<?',(t+'/',t+'0')).fetchall()
   q.extend(x[0] for x in matches if x[0] not in seen)
  elif t not in seen:q.append(t)
 if len(seen)%20000==0:(o/'protection_progress.json').write_text(json.dumps(dict(seen=len(seen),queue=len(q),directories=len(dirs))))
c.executemany("update files set protected=1,reason='protected_live_chain_or_manifest_dependency' where path=?",((p,) for p in seen));c.commit()
with (o/'runtime/protected_paths.csv').open('w') as f:
 import csv
 w=csv.writer(f);w.writerow(['path','device','inode','logical_bytes','reason']);w.writerows(c.execute('select path,device,inode,logical_bytes,reason from files where protected=1'))
(o/'references.json').write_text(json.dumps(dict(edges=c.execute('select count(*) from refs').fetchone()[0],protected_paths=len(seen),expanded_directories=len(dirs),seconds=time.time()-start,quick_check=c.execute('pragma quick_check').fetchone()[0],scope='existing JSON manifests and symlink dependency closure; source import audit is separate'),indent=2))
print((o/'references.json').read_text());c.close()
