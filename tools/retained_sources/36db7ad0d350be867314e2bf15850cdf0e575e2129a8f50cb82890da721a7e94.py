import pathlib,json,os,sqlite3,time,hashlib
import torch
os.nice(15);torch.set_num_threads(1)
R=pathlib.Path('/home/CNS2025331827/docs/bc+rl_RSS');O=R/'outputs/maintenance_20261123';c=sqlite3.connect(O/'inventory.sqlite',timeout=60);c.row_factory=sqlite3.Row
rows=c.execute("select * from files where path like 'outputs/visuotactile/run/%/training/interrupted_partial_epoch_%' and path not like '%tight_paired_dagger_20261122_01%' and kind='checkpoint_or_tensor_unchecked'").fetchall();review=[];deletions=[]
active_files={x['path'] for x in json.loads((O/'runtime/current_source_identity.json').read_text())['files']}
for row in rows:
 d=dict(row);p=R/d['path'];keep=[p.parent/'best.pt',p.parent/'last.pt'];refs=[list(x) for x in c.execute('select referrer,field from refs where target=?',(d['path'],)).fetchall()]
 item=dict(path=d['path'],references=refs,retained=[str(x.relative_to(R)) for x in keep])
 try:
  assert all(x.exists() for x in keep)
  assert not any(ref.endswith(('/continuation.json','/configuration.json','/selected.json','/deployment.json')) for ref,field in refs)
  partial=torch.load(p,map_location='cpu',weights_only=False,mmap=True);last=torch.load(keep[1],map_location='cpu',weights_only=False,mmap=True);best=torch.load(keep[0],map_location='cpu',weights_only=False,mmap=True)
  item.update(partial_epoch=partial.get('epoch'),partial_update=partial.get('updates'),last_epoch=last.get('epoch'),last_update=last.get('updates'),best_epoch=best.get('epoch'),best_update=best.get('updates'),partial_keys=list(partial),last_keys=list(last))
  assert isinstance(last.get('updates'),int) and last['updates']>=partial['updates']
  assert any(k in last for k in ('optimizer','optimizer_state','optimizer_state_dict')),'retained full optimizer needed'
  del partial,last,best
  s=p.lstat();assert (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)==(d['device'],d['inode'],d['logical_bytes'],d['mtime_ns'])
  item.update(decision='delete',reason='closed discarded partial epoch; full final last including optimizer and selected best retained; no continuation/config/selected/deployment reference')
  review.append(item)
 except (AssertionError,OSError,KeyError) as exc:item.update(decision='keep',missing=repr(exc));review.append(item)
(O/'checkpoint_review.json').write_text(json.dumps(review,indent=2))
for item in review:
 if item['decision']!='delete':continue
 p=R/item['path'];s=p.stat();p.unlink();deletions.append(dict(path=item['path'],action='deleted_unselected_partial_checkpoint',reason=item['reason'],device=s.st_dev,inode=s.st_ino,nlink_before=s.st_nlink,logical_bytes=s.st_size,allocated_bytes=s.st_blocks*512,freed_allocated_bytes=s.st_blocks*512 if s.st_nlink==1 else 0,retained=item['retained'],utc=time.time()));c.execute("update files set action='deleted',reason=? where path=?",(item['reason'],item['path']))
c.commit()
# Verify full bytes before removing a different-inode duplicate.
p=R/'outputs/visuotactile/run/tight_budget_20261116_01/A/training/best_before_first_lr_reduction.pt';q=p.parent/'best.pt'
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
if p.exists() and q.exists():
 a,b=digest(p),digest(q);pair=dict(candidate=str(p.relative_to(R)),canonical=str(q.relative_to(R)),candidate_sha256=a,canonical_sha256=b,equal=a==b,source='complete SHA256 of both different inodes')
 (O/'checkpoint_duplicate_review.json').write_text(json.dumps(pair,indent=2))
 if a==b:
  s=p.stat();p.unlink();deletions.append(dict(path=str(p.relative_to(R)),action='deleted_byte_identical_snapshot',reason='complete SHA256 matches retained formal best.pt; only descriptive inventory references',device=s.st_dev,inode=s.st_ino,nlink_before=s.st_nlink,logical_bytes=s.st_size,allocated_bytes=s.st_blocks*512,freed_allocated_bytes=s.st_blocks*512 if s.st_nlink==1 else 0,canonical=str(q.relative_to(R)),sha256=a,utc=time.time()));c.execute("update files set action='deleted',reason=?,sha256=? where path=?",('full SHA duplicate of retained formal best.pt',a,str(p.relative_to(R))));c.commit()
with (O/'checkpoint_deletions.jsonl').open('w') as f:
 for d in deletions:f.write(json.dumps(d)+'\n')
(O/'checkpoint_cleanup_result.json').write_text(json.dumps(dict(paths=len(deletions),freed_allocated_bytes=sum(d['freed_allocated_bytes'] for d in deletions),logical_bytes=sum(d['logical_bytes'] for d in deletions)),indent=2));print((O/'checkpoint_cleanup_result.json').read_text())
