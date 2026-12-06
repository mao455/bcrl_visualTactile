"""Read HDF5 metadata only, one worker; never read image/tensor payload arrays."""
import os,csv,gzip,json,pathlib,datetime,collections,time
import h5py
os.nice(15)
R=pathlib.Path('/home/CNS2025331827/docs/bc+rl_RSS');O=R/'outputs/maintenance_20261123';TZ=datetime.timezone(datetime.timedelta(hours=8))
def read(p):
 try:return json.loads(p.read_text())
 except (OSError,ValueError):return {}
def iso(t):return datetime.datetime.fromtimestamp(t,TZ).isoformat()
with gzip.open(O/'files.csv.gz','rt') as f:rows=list(csv.DictReader(f))
manifests=collections.defaultdict(list);original={}
manifest=R/'outputs/visuotactile/data/close_v4/manifest.json';m=read(manifest)
for e in m.get('episodes',[]):
 p=manifest.parent/e['directory']/'data.h5';original[str(p)]=e
for row in rows:
 if row['path'].endswith('/state_data/data.json') and '/project_archive/' not in row['path']:
  p=R/row['path'];obj=read(p)
  for identity,e in obj.get('entries',{}).items():
   if not isinstance(e,dict) or not isinstance(e.get('path'),str):continue
   split=e.get('split',next((s for s,ids in obj.get('splits',{}).items() if identity in ids),'unknown'))
   try:target=str(pathlib.Path(e['path']).resolve())
   except OSError:target=e['path']
   manifests[target].append(dict(manifest=row['path'],identity=identity,split=split,episode=e.get('episode'),source_sha256=e.get('source_sha256')))
headers={};counts=collections.Counter();missing=[];start=time.time()
with gzip.open(O/'hdf5_headers.jsonl.gz','wt') as stream:
 for row in rows:
  if row['kind'] not in ('hdf5_unchecked','hdf5_lossless_archive'):continue
  p=R/row['path'];key=(row['device'],row['inode']);entry=dict(path=row['path'],device=row['device'],inode=row['inode'],bytes=int(row['logical_bytes']),run=row['run'])
  try:target=str(p.resolve())
  except OSError:target=str(p)
  entry['manifest_memberships']=manifests.get(target,[])
  old=original.get(target);result=read(p.parent/'result.json');entry['result_path']=str((p.parent/'result.json').relative_to(R)) if result else 'unknown'
  entry['seed']=result.get('seed',old.get('seed','unknown') if old else 'unknown');entry['episode_id']=result.get('identity',old.get('id',p.parent.name) if old else p.parent.name)
  entry['outcome']='success' if result.get('success') is True else ('failed' if result.get('success') is False else (old.get('outcome','unknown') if old else 'unknown'))
  if result.get('software_complete') is False or result.get('complete') is False:entry['outcome']='incomplete'
  entry['admission']='admitted_manifest' if entry['manifest_memberships'] or old else ('held_out_result' if result.get('split') in ('test','validation') else 'not_in_found_manifests')
  entry['split']=result.get('split','archive400' if old else 'unknown');entry['termination']={k:v for k,v in result.get('reasons',{}).items() if v} if isinstance(result.get('reasons'),dict) else result.get('reason','unknown')
  entry['takeover_tick']=result.get('actual_takeover_tick',result.get('takeover_tick','unknown'));entry['generated_time']='unknown';entry['generation_source']='unknown'
  for field in ('started_utc','started','utc','finished_utc','finished'):
   val=result.get(field)
   if isinstance(val,(int,float)) and 1600000000<val<2200000000:entry['generated_time']=iso(val);entry['generation_source']=entry['result_path']+':'+field;break
  if row['kind']=='hdf5_lossless_archive':
   entry.update(use='numeric_lossless_archive_unopened',header_check='deferred: do not decompress during live training',episode_count='unknown')
  elif 'tight_paired_dagger_20261122_01' in row['path']:
   entry.update(use='active_job_payload',header_check='deferred_active_chain',episode_count=1)
  elif key in headers:
   entry.update(headers[key]);entry['copy']='same_inode_alias'
  else:
   try:
    datasets=[]
    with h5py.File(p,'r') as h:
     def visit(name,obj):
      if isinstance(obj,h5py.Dataset):datasets.append(dict(name=name,shape=list(obj.shape),dtype=str(obj.dtype)))
     h.visititems(visit)
     episodes=list(h['episodes'].keys()) if 'episodes' in h else (['episode'] if 'episode' in h else [])
     meta={}
     for attr in ('metadata_json','metadata'):
      if attr in h.attrs:
       try:meta=json.loads(h.attrs[attr]);break
       except (ValueError,TypeError):pass
     for field in ('started_utc','started','utc','created_utc','collected_utc'):
      val=meta.get(field)
      if entry['generated_time']=='unknown' and isinstance(val,(int,float)) and 1600000000<val<2200000000:entry['generated_time']=iso(val);entry['generation_source']=row['path']+':HDF5 metadata_json.'+field;break
     has_images=any(('frames/rgb' in d['name'] or 'observation_after/image' in d['name'] or 'depth_m' in d['name'] or 'image' in d['name'].lower()) and len(d['shape'])>=3 for d in datasets)
     small=dict(use='full_sensor_demonstration' if has_images else 'numeric_only',header_check='read_only_h5py_dataset_metadata_no_array_read',episode_count=len(episodes) or 1,episode_names=episodes,datasets=datasets)
     headers[key]=small;entry.update(small)
   except (OSError,ValueError,KeyError) as exc:entry.update(use='unreadable_or_missing',header_check=repr(exc),episode_count='unknown');missing.append(row['path'])
  counts[(entry['use'],entry['outcome'],entry['admission'])]+=1
  stream.write(json.dumps(entry,ensure_ascii=False)+'\n')
  if sum(counts.values())%64==0:(O/'hdf5_progress.json').write_text(json.dumps(dict(paths=sum(counts.values()),seconds=time.time()-start)))
check=[]
for path,e in original.items():
 p=pathlib.Path(path)
 try:s=p.stat();want=e.get('files',{}).get('data.h5',{});check.append(dict(path=str(p.relative_to(R)),exists=True,size=s.st_size,expected_size=want.get('bytes'),size_match=s.st_size==want.get('bytes'),sha256_recorded=want.get('sha256'),sha_rehashed=False))
 except OSError:check.append(dict(path=path,exists=False))
(O/'original400_check.json').write_text(json.dumps(dict(manifest=str(manifest),episodes=len(m.get('episodes',[])),unique_ids=len({e['id'] for e in m.get('episodes',[])}),checks=check,scope='today existence and size vs original manifest; no 70GiB rehash during live job'),indent=2))
(O/'hdf5_summary.json').write_text(json.dumps(dict(seconds=time.time()-start,paths=sum(counts.values()),unique_opened_inodes=len(headers),groups=[dict(use=k[0],outcome=k[1],admission=k[2],paths=v) for k,v in counts.items()],errors=missing),indent=2));print((O/'hdf5_summary.json').read_text()[:1600])
