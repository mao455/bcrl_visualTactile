"""Authorized old-V retirement. Requires completed scientific and reload audits."""
from pathlib import Path
import collections,json,os,shutil,time
from visuotactile.vitac_training import sha
from visuotactile.vitac_data import read_json
from visuotactile.training_resources import atomic_json
root=Path(__file__).resolve().parent
assert read_json(root/'audit_export_complete.json')['passed']
assert read_json(root/'pipeline_complete.json')['final32_attempts_exhausted']
assert read_json(root/'independent_final_reload.json')['passed']
oldroots=[root.parent/'vitacformer_migration_20261129_01',root.parent/'vitacformer_readout_20261129_01']
protected=[]
for row in read_json(root/'raw_source_protection_audit.json')['files']:protected.append(Path(row['path']).resolve())
freeze=read_json(root/'final32/freeze.json')
for pair in freeze['pairs'].values():
 for key in (['checkpoint'] if pair.get('policy_kind')=='vitacformer' else ['frontend','backend']):protected.append(Path(pair[key]).resolve())
protected += [root/'candidate/training/resume.pt',root/'data/records.pt',root/'data/normalization.json']
candidates=[]
for base in oldroots:
 for p in base.rglob('*'):
  if not p.is_file() or p.is_symlink():continue
  if p.suffix=='.pt' and p.stat().st_size>10*2**20:
   candidates.append((p,'derived_preprocessed_records' if p.name=='records.pt' else 'retired_V_parameters'))
  elif p.parent.name=='rgb180x320' and p.suffix=='.npy':candidates.append((p,'rebuildable_old_RGB'))
  elif p.name.startswith('core') and p.stat().st_size>2**20:candidates.append((p,'failed_startup_dump'))
assert not any(p.resolve() in protected for p,_ in candidates)
keys={(p.stat().st_dev,p.stat().st_ino) for p,_ in candidates}
consumers=[]
for process in Path('/proc').iterdir():
 if not process.name.isdigit() or int(process.name)==os.getpid():continue
 try:
  cmd=(process/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
  hits=[]
  for fd in (process/'fd').iterdir():
   try:
    st=fd.stat()
    if (st.st_dev,st.st_ino) in keys:hits.append(os.readlink(fd))
   except OSError:pass
  maps=(process/'maps').read_text(errors='replace')
  hits.extend(str(p) for p,_ in candidates if str(p) in maps)
  if hits:consumers.append(dict(pid=int(process.name),command=cmd,paths=sorted(set(hits))))
 except (OSError,PermissionError):pass
assert not consumers,consumers
# The new configuration never depends on an old experiment directory after retirement.
cache=root/'data/rgb180x320'
assert cache.is_symlink() and cache.resolve()==oldroots[1]/'data/rgb180x320'
atomic_json(root/'cache_rebuild_contract.json',dict(unique_sources=str(root/'data/records.pt'),
    source_pool='outputs/visuotactile/run/tight_full_curve_20261127_01/plus_corrected24/B/state_data/data.json',
    command='.venv_isaacsim/bin/python -m tools.vitac_execution_study rebuild-cache --root '+str(root),
    online_model_requires_training_RGB_cache=False,deleted_cache_is_derived=True))
cache.unlink();cache.mkdir()
before=shutil.disk_usage(root);rows=[]
for p,category in candidates:
 st=p.stat();rows.append(dict(path=str(p),category=category,sha256=sha(p),device=st.st_dev,inode=st.st_ino,
     links_before=st.st_nlink,allocated_bytes=st.st_blocks*512,logical_bytes=st.st_size))
atomic_json(root/'cleanup_before.json',dict(utc=time.time(),disk_usage=before._asdict(),consumers=consumers,files=rows,
    protected=[str(p) for p in protected],scope='New study authorized old V assets only. No historical release counted again.'))
groups=collections.defaultdict(list)
for row in rows:groups[(row['device'],row['inode'])].append(row)
released=sum(group[0]['allocated_bytes'] for group in groups.values() if len(group)==group[0]['links_before'])
retained_links=[group for group in groups.values() if len(group)!=group[0]['links_before']]
for row in rows:
 p=Path(row['path']);st=p.stat()
 assert (st.st_dev,st.st_ino)==(row['device'],row['inode'])
 p.unlink();row['deleted']=True
 atomic_json(root/'cleanup_progress.json',dict(deleted=sum(x.get('deleted',False) for x in rows),total=len(rows),latest=row['path'],utc=time.time()))
after=shutil.disk_usage(root)
assert all(not Path(row['path']).exists() for row in rows)
for p in protected:assert p.exists(),str(p)
atomic_json(root/'cleanup_complete.json',dict(passed=True,utc=time.time(),files=rows,paths_deleted=len(rows),
    independent_inodes=len(groups),allocated_bytes_released=released,released_gib=released/2**30,
    retained_hardlinks=retained_links,disk_before=before._asdict(),disk_after=after._asdict(),
    free_delta_bytes=after.free-before.free,old_weights_deleted=True,
    statement='SHA values identify deleted weights and are not weight backups. Raw262 sources, original400, formalA/B and new V assets preserved. Old RGB can be reconstructed from unique sources; the new online model has no training-cache dependency.'))
for base in oldroots:
 atomic_json(base/'OLD_WEIGHTS_DELETED.json',dict(utc=time.time(),deleted_by=root.name,manifest=str(root/'cleanup_complete.json'),old_weights_deleted=True,sha_is_not_backup=True))
print('Deleted',len(rows),'paths; independent allocated GiB',released/2**30)
