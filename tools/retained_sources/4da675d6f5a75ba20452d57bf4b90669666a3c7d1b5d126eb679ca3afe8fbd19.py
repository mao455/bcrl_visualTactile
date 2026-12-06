"""Second-round, one-worker metadata audit and explicitly scoped retirement cleanup."""
import os,sys,pathlib,sqlite3,json,csv,stat,time,datetime,collections,gzip,hashlib,subprocess
R=pathlib.Path('/home/CNS2025331827/docs/bc+rl_RSS'); O=R/'outputs/maintenance_20261123'; W=O/'round2'
ACTIVE='tight_paired_dagger_20261122_01'; RUN=R/'outputs/visuotactile/run'; AR=RUN/ACTIVE; DIAG=R/'outputs/diagnostics'/ACTIVE
TZ=datetime.timezone(datetime.timedelta(hours=8)); G=2**30

def now():return datetime.datetime.now(TZ).isoformat()
def dump(n,d):
 p=W/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def rel(p):return str(pathlib.Path(p).relative_to(R))
def runof(p):
 a=p.split('/');return a[3] if a[:3]==['outputs','visuotactile','run'] and len(a)>3 else '/'.join(a[:2])
def df():
 s=os.statvfs(R);return dict(total=s.f_blocks*s.f_frsize,used=(s.f_blocks-s.f_bfree)*s.f_frsize,available=s.f_bavail*s.f_frsize)
def processes():
 out=[];fds=[]
 for p in pathlib.Path('/proc').glob('[0-9]*'):
  try:
   cmd=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace');cwd=os.readlink(p/'cwd')
   if ('tight_' in cmd or cwd.startswith(str(R))) and 'round2.py' not in cmd and 'python - <<' not in cmd:
    out.append(dict(pid=int(p.name),command=cmd,cwd=cwd,status=(p/'status').read_text()))
   for fd in (p/'fd').iterdir():
    try:
     target=os.readlink(fd)
     if target.startswith(str(R)):
      s=fd.stat();fds.append(dict(pid=int(p.name),fd=fd.name,target=target,device=s.st_dev,inode=s.st_ino,allocated=s.st_blocks*512))
    except OSError:pass
  except OSError:pass
 return out,fds

def snap(label):
 # Metadata only, never follow directory links. Round2 ledger footprint is measured separately.
 p=W/'snapshot.sqlite';c=sqlite3.connect(p);c.execute('pragma journal_mode=OFF');c.execute('pragma synchronous=OFF')
 c.execute(f'create table {label}(path text primary key,device int,inode int,mode int,nlink int,size int,allocated int,mtime_ns int,ctime_ns int,target text)')
 start=now();disk=df();errors=[];stack=[R];batch=[];seen=set();tot=collections.Counter();runs=collections.Counter();count=0
 while stack:
  parent=stack.pop()
  try:entries=list(os.scandir(parent))
  except OSError as e:errors.append([str(parent),str(e)]);continue
  for e in entries:
   path=pathlib.Path(e.path);srel=rel(path)
   if srel=='outputs/maintenance_20261123/round2':continue
   try:
    s=e.stat(follow_symlinks=False);target=os.readlink(e.path) if stat.S_ISLNK(s.st_mode) else ''
    batch.append((srel,s.st_dev,s.st_ino,s.st_mode,s.st_nlink,s.st_size,s.st_blocks*512,s.st_mtime_ns,s.st_ctime_ns,target));count+=1
    if stat.S_ISDIR(s.st_mode):stack.append(path)
    key=s.st_dev,s.st_ino
    if key not in seen:
     seen.add(key);tot['allocated']+=s.st_blocks*512;tot['logical']+=s.st_size;runs[runof(srel)]+=s.st_blocks*512
    if len(batch)>=2000:c.executemany(f'insert into {label} values(?,?,?,?,?,?,?,?,?,?)',batch);batch=[]
   except OSError as e:errors.append([srel,str(e)])
 if batch:c.executemany(f'insert into {label} values(?,?,?,?,?,?,?,?,?,?)',batch)
 c.execute(f'create index {label}_inode on {label}(device,inode)');c.commit();c.close()
 pr,fd=processes();dump(label+'_processes.json',dict(as_of=now(),processes=pr,open_project_files=fd))
 out=dict(start=start,end=now(),timezone='Asia/Shanghai UTC+08:00',df_start=disk,df_end=df(),paths=count,unique_inodes=len(seen),allocated_bytes=tot['allocated'],logical_bytes=tot['logical'],largest_runs=[dict(run=k,allocated_bytes=v,GiB=v/G) for k,v in runs.most_common()],errors=errors,scope='entire project including .git, old maintenance and directory blocks, excluding round2 audit directory; no symlink traversal')
 dump(label+'.json',out);print(json.dumps({k:out[k] for k in ['paths','allocated_bytes','largest_runs']})[:7000],flush=True)

if __name__=='__main__':
 if sys.argv[1]=='snapshot':snap(sys.argv[2])
