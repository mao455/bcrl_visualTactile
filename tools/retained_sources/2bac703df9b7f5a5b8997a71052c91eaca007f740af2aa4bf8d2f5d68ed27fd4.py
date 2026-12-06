"""Single-worker project inventory. No CUDA or deletion on import/inventory."""
import argparse, collections, csv, ctypes, datetime as dt, gzip, hashlib
import json, os, pathlib, re, sqlite3, stat, subprocess, time

ROOT = pathlib.Path('/home/CNS2025331827/docs/bc+rl_RSS')
OUT = ROOT/'outputs/maintenance_20261123'
ACTIVE = 'tight_paired_dagger_20261122_01'
TZ = dt.timezone(dt.timedelta(hours=8))
DB = OUT/'inventory.sqlite'
MEDIA = {'.png','.jpg','.jpeg','.mp4','.webm','.avi','.mov','.gif','.bmp','.tif','.tiff'}
libc = ctypes.CDLL(None, use_errno=True)

def iso(value):
    return dt.datetime.fromtimestamp(value,TZ).isoformat() if value else 'unknown'

def birth(path):
    buf=ctypes.create_string_buffer(256)
    if libc.statx(-100,os.fsencode(path),0x100,0x800,buf)==0:
        mask=ctypes.c_uint.from_buffer(buf,0).value
        if mask & 0x800:
            sec=ctypes.c_longlong.from_buffer(buf,80).value
            ns=ctypes.c_uint.from_buffer(buf,88).value
            return iso(sec+ns/1e9)
    return 'unknown'

def dump(name,obj):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')

def kind(p):
    n=p.name.lower();parts=p.parts
    if p.suffix.lower() in MEDIA:return 'asset_texture' if 'assets' in parts else 'exported_media'
    if n.endswith(('.h5','.hdf5')):return 'hdf5_unchecked'
    if n.endswith(('.h5.zst','.hdf5.zst')):return 'hdf5_lossless_archive'
    if n.endswith(('.pt','.pth','.pt.zst','.pth.zst')):
        if 'visual_features' in str(p):return 'frozen_visual_features'
        if any(x in n for x in ('statistics','normaliz')):return 'normalization'
        if any(x in str(p).lower() for x in ('dino','expert','pretrained')):return 'encoder_or_expert'
        if any(x in parts for x in ('nominal','state_data','cache','plans')):return 'derived_tensor'
        if any(x in n for x in ('rng','noise_state')):return 'rng_state'
        return 'checkpoint_or_tensor_unchecked'
    if p.suffix in ('.json','.jsonl','.csv','.npz','.npy'):return 'numeric_or_receipt'
    if p.suffix in ('.py','.sh','.yaml','.yml','.toml'):return 'source_or_configuration'
    if p.suffix=='.md':return 'documentation'
    return 'other'

def inventory():
    OUT.mkdir(exist_ok=True)
    if DB.exists():raise FileExistsError(DB)
    con=sqlite3.connect(DB);con.execute('pragma journal_mode=OFF');con.execute('pragma synchronous=OFF')
    con.execute('''create table files(path text primary key,run text,round text,episode text,kind text,
      logical_bytes integer,allocated_bytes integer,device integer,inode integer,nlink integer,
      mode integer,mtime_ns integer,ctime_ns integer,birth_time text,modified_time text,
      generated_time text,generation_source text,link_target text,outcome text,split text,
      seed text,protected integer,reason text,sha256 text,action text)''')
    con.execute('create table refs(referrer text,target text,field text,primary key(referrer,target,field))')
    con.execute('create index refs_target_idx on refs(target)')
    rows=[];errors=[];start=time.time();count=0
    stack=[ROOT]
    while stack:
        folder=stack.pop()
        try:entries=list(os.scandir(folder))
        except OSError as e:errors.append([str(folder),repr(e)]);continue
        for e in entries:
            p=pathlib.Path(e.path);rel=str(p.relative_to(ROOT))
            if rel=='.git' or rel.startswith('outputs/maintenance_20261123'):continue
            try:
                s=e.stat(follow_symlinks=False)
                if stat.S_ISDIR(s.st_mode):stack.append(p);continue
                parts=p.relative_to(ROOT).parts
                # A run is the first component below outputs/visuotactile/run.
                run=parts[3] if len(parts)>3 and parts[:3]==('outputs','visuotactile','run') else (parts[2] if len(parts)>2 and parts[:2]==('outputs','diagnostics') else '')
                rnd=next((x for x in parts if re.match(r'round[_-]?\d',x)),'unknown')
                k='symlink' if stat.S_ISLNK(s.st_mode) else kind(p)
                protected=int(ACTIVE in rel or k in ('frozen_visual_features','normalization','encoder_or_expert') or rel.startswith(('outputs/visuotactile/data/','assets/','pretrained_')))
                reason='active_job_entire_chain' if ACTIVE in rel else ('protected_data_or_model' if protected else 'await_reference_and_purpose_audit')
                target=os.readlink(p) if stat.S_ISLNK(s.st_mode) else ''
                rows.append((rel,run,rnd,'unknown',k,s.st_size,s.st_blocks*512,s.st_dev,s.st_ino,s.st_nlink,s.st_mode,s.st_mtime_ns,s.st_ctime_ns,birth(p),iso(s.st_mtime),'unknown','unknown',target,'unknown','unknown','unknown',protected,reason,'','keep'))
                count+=1
                if target:
                    resolved=str(p.resolve(strict=False))
                    if resolved.startswith(str(ROOT)+'/'):con.execute('insert or ignore into refs values(?,?,?)',(rel,str(pathlib.Path(resolved).relative_to(ROOT)),'symlink'))
                if len(rows)>=1000:con.executemany('insert into files values('+','.join('?'*25)+')',rows);rows=[];con.commit()
            except (OSError,ValueError) as ex:errors.append([rel,repr(ex)])
    if rows:con.executemany('insert into files values('+','.join('?'*25)+')',rows)
    con.execute('create index inode_idx on files(device,inode)');con.execute('create index kind_idx on files(kind)');con.commit()
    dump('scan.json',dict(started=iso(start),finished=iso(time.time()),paths=count,errors=errors,scope='lstat no symlink traversal; excludes .git object database and this new maintenance directory; concurrent mutations recorded separately',timezone='Asia/Shanghai UTC+08:00',creation_time='statx birth time if supplied; ctime is inode change time, never creation/generation'))
    con.close();summary()

def walk_strings(obj,field=''):
    if isinstance(obj,dict):
        for k,v in obj.items():
            if isinstance(k,str) and (k.startswith(str(ROOT)) or '/' in k):yield field+'.<key>',k
            yield from walk_strings(v,field+'.'+str(k))
    elif isinstance(obj,list):
        for v in obj:yield from walk_strings(v,field+'[]')
    elif isinstance(obj,str):yield field,obj

def references():
    con=sqlite3.connect(DB,timeout=60);con.execute('pragma case_sensitive_like=ON');errors=[];read_bytes=0;rows=0
    # Read existing manifests and receipts once, one worker. Never open payloads.
    for path,size in con.execute("select path,logical_bytes from files where kind='numeric_or_receipt' and path like '%.json' and (logical_bytes<8388608 or (path like '%manifest.json' and logical_bytes<33554432)) order by logical_bytes") .fetchall():
        p=ROOT/path
        if 'project_archive/' in path:continue
        try:
            obj=json.loads(p.read_text());read_bytes+=size
        except (OSError,ValueError) as e:errors.append([path,str(e)[:180]]);continue
        for field,v in walk_strings(obj):
            if len(v)>4096 or '\n' in v:continue
            options=[]
            if v.startswith(str(ROOT)+'/'):options=[pathlib.Path(v)]
            elif '/' in v and not v.startswith(('http','s3:','gs:')):options=[ROOT/v,p.parent/v]
            for target in options:
                try:
                    if not target.exists():continue
                    target=target.resolve()
                    if not target.is_relative_to(ROOT) or target==ROOT:continue
                    rel=str(target.relative_to(ROOT))
                    con.execute('insert or ignore into refs values(?,?,?)',(path,rel,field));rows+=1
                    break
                except (OSError,ValueError):pass
        # Result metadata applies to the containing episode, not sibling runs.
        if p.name=='result.json' and isinstance(obj,dict):
            successful=obj.get('success',obj.get('successful',None));reason=obj.get('termination_reason',obj.get('reason',obj.get('stop_reason','')))
            outcome='success' if successful is True else ('failed' if successful is False else 'unknown')
            if obj.get('complete') is False:outcome='incomplete'
            seed=obj.get('seed',obj.get('reset_seed','unknown'))
            generated='unknown';src='unknown'
            for key in ('started_utc','started','utc','timestamp','finished_utc','ended_utc','finished'):
                val=obj.get(key)
                if isinstance(val,(int,float)) and 1600000000<val<2200000000:generated=iso(val);src=path+':'+key;break
                if isinstance(val,str) and re.match(r'20\d\d-',val):generated=val;src=path+':'+key+' (source timezone as recorded)';break
            parent=str(p.parent.relative_to(ROOT))
            con.execute("update files set episode=?,outcome=?,seed=?,generated_time=?,generation_source=? where path like ? and kind in ('hdf5_unchecked','exported_media','hdf5_lossless_archive')",(parent,outcome,str(seed),generated,src,parent+'/%'))
        if rows%1000==0:con.commit()
    con.commit()
    # Current job and diagnostic trees seed a conservative transitive closure.
    seen=set();queue=[r[0] for r in con.execute('select path from files where protected=1')]
    while queue:
        ref=queue.pop()
        if ref in seen:continue
        seen.add(ref)
        for (t,) in con.execute('select target from refs where referrer=?',(ref,)).fetchall():
            if (ROOT/t).is_dir():
                # Project/cwd/root/config parent pointers aren't whole-project dependencies.
                if t in ('outputs','outputs/visuotactile','outputs/visuotactile/run','tools','visuotactile','configs','research_docs','outputs/diagnostics'):continue
                matches=[r[0] for r in con.execute('select path from files where path like ?',(t+'/%',))]
            else:matches=[t]
            for m in matches:
                if m not in seen:queue.append(m)
    con.executemany("update files set protected=1,reason='active_or_protected_manifest_transitive_dependency' where path=?",((p,) for p in seen));con.commit()
    dump('references.json',dict(reference_edges=con.execute('select count(*) from refs').fetchone()[0],json_read_bytes=read_bytes,protected_paths=len(seen),errors=errors,scope='existing JSON receipts/manifests and symbolic links; source strings audited separately; historical evidence references do not themselves authorize deletion'))
    con.close();summary()

def summary():
    con=sqlite3.connect(DB)
    rows=con.execute('select path,device,inode,logical_bytes,allocated_bytes,kind,outcome,episode from files where action!=?',('deleted',)).fetchall()
    uniq={};dirs=collections.Counter();groups=collections.defaultdict(lambda:[0,0,0,set()])
    for p,d,i,s,b,k,o,e in rows:
        if (d,i) in uniq:continue
        uniq[d,i]=p
        g=groups[k+'|'+o];g[0]+=1;g[1]+=s;g[2]+=b
        if e!='unknown':g[3].add(e)
        parts=pathlib.PurePosixPath(p).parts
        for depth in range(1,min(6,len(parts))):dirs['/'.join(parts[:depth])]+=b
    dump('summary.json',dict(as_of=iso(time.time()),paths=len(rows),unique_inodes=len(uniq),logical_bytes=sum(v[1] for v in groups.values()),allocated_bytes=sum(v[2] for v in groups.values()),groups={k:dict(unique_files=v[0],logical_bytes=v[1],allocated_bytes=v[2],episodes=len(v[3])) for k,v in groups.items()},largest_directories=dirs.most_common(45)))
    with gzip.open(OUT/'files.csv.gz','wt',newline='') as f:
        cur=con.execute('select f.*, (select count(*) from refs r where r.target=f.path) as reference_count from files f order by path');w=csv.writer(f);w.writerow([x[0] for x in cur.description]);w.writerows(cur)
    con.close()

def runtime():
    procs=[];fds=[]
    for pid in os.listdir('/proc'):
        if not pid.isdigit():continue
        base=pathlib.Path('/proc')/pid
        try:
            cmd=(base/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
            if ACTIVE not in cmd or 'python' not in cmd:continue
            cwd=os.readlink(base/'cwd');status=(base/'status').read_text()
            if 'audit.py' in cmd:continue
            procs.append(dict(pid=int(pid),cmd=cmd,cwd=cwd,exe=os.readlink(base/'exe'),affinity=sorted(os.sched_getaffinity(int(pid))),ppid=next(x for x in status.splitlines() if x.startswith('PPid:'))))
            for fd in (base/'fd').iterdir():
                try:
                    target=os.readlink(fd)
                    if target.startswith(str(ROOT)):
                        s=fd.stat();fds.append(dict(pid=int(pid),fd=fd.name,path=target,device=s.st_dev,inode=s.st_ino))
                except OSError:pass
        except OSError:pass
    logs=[];live=ROOT/'outputs/visuotactile/run'/ACTIVE
    for role in 'AB':
        folder=live/'learning'/role/'training'
        for name in ('selected.json','deployment.json','progress.json','training.jsonl','updates.jsonl','log.jsonl','metrics.jsonl'):
            p=folder/name
            if not p.exists():continue
            s=p.stat()
            with p.open('rb') as f:f.seek(max(0,s.st_size-1600));tail=f.read().decode(errors='replace')
            logs.append(dict(path=str(p.relative_to(ROOT)),size=s.st_size,mtime_ns=s.st_mtime_ns,tail=tail))
    for folder in (live/'cycle_logs',ROOT/'outputs/diagnostics'/ACTIVE/'driver_main_recovery05'):
        if folder.exists():
            for p in folder.glob('*'):
                if p.is_file() and p.suffix in ('.json','.log'):
                    s=p.stat()
                    with p.open('rb') as f:f.seek(max(0,s.st_size-1400));tail=f.read().decode(errors='replace')
                    logs.append(dict(path=str(p.relative_to(ROOT)),size=s.st_size,mtime_ns=s.st_mtime_ns,tail=tail))
    result=dict(as_of=iso(time.time()),head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip(),processes=procs,open_project_files=fds,logs=logs)
    dump('runtime/snapshot_'+str(int(time.time()))+'.json',result)
    print(json.dumps(dict(processes=[dict(pid=p['pid'],cmd=p['cmd'][:150],affinity=p['affinity']) for p in procs],open_files=len(fds),logs=[dict(path=p['path'],size=p['size']) for p in logs]),indent=2))

if __name__=='__main__':
    os.nice(15)
    parser=argparse.ArgumentParser();parser.add_argument('operation',choices=['inventory','references','summary','runtime']);args=parser.parse_args()
    globals()[args.operation]()
