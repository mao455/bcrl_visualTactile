import pathlib,os,json,subprocess,hashlib,stat,time,shutil
R=pathlib.Path('/home/CNS2025331827/docs/bc+rl_RSS');O=R/'outputs/project_archive/20261118';A=O/'worktrees';A.mkdir(exist_ok=True)
rows=json.load(open('/tmp/tight-unify-20261118/directories.json'))['directories'];seen={};released=0;count=0
journal=(O/'archive_journal.jsonl').open('a',buffering=1)
def event(**x):journal.write(json.dumps(dict(time=time.time(),**x))+'\n')
def git(p,*args):return subprocess.check_output(['git','-C',str(p),*args],text=True).strip()
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
for row in rows[1:]:
 old=pathlib.Path(row['path'])
 if old.name!='bc+rl_RSS_continuous_vision_20261114':continue
 assert not row['process_pids'],old
 if old.is_symlink():continue
 # Fresh process cwd/fd checks immediately before each move, no historic PID assumption.
 for proc in pathlib.Path('/proc').iterdir():
  if not proc.name.isdigit():continue
  try:
   paths=[os.readlink(proc/'cwd')]+[os.readlink(f) for f in (proc/'fd').iterdir()]
   assert not any(p==str(old) or p.startswith(str(old)+'/') for p in paths),(old,proc)
  except (OSError,PermissionError):pass
 status=git(old,'status','--porcelain=v1','--untracked-files=all');head=git(old,'rev-parse','HEAD');new=A/old.name
 tag='archive/unify-20261118/'+old.name
 subprocess.run(['git','-C',str(R),'update-ref','refs/tags/'+tag,head],check=True)
 event(action='move_intent',old=str(old),new=str(new),head=head,status=status,tag=tag)
 subprocess.run(['git','-C',str(R),'worktree','move',str(old),str(new)],check=True)
 old.symlink_to(new,target_is_directory=True)
 assert git(new,'status','--porcelain=v1','--untracked-files=all')==status
 event(action='move_complete',old=str(old),new=str(new),head=head)
 # Only archive-local, tracked, byte-identical regular files. No data/model
 # symlink traversal, no linking to the writable current project.
 for rel in git(new,'ls-files','-z').split('\0'):
  if not rel:continue
  p=new/rel
  if p.is_symlink() or not p.is_file():continue
  s=p.stat();mode=stat.S_IMODE(s.st_mode);readonly=mode & ~0o222
  if s.st_size>=128*1024:
   h=digest(p);key=(h,s.st_size,readonly)
   if key in seen:
    keep=seen[key];assert digest(keep)==h
    event(action='dedup_intent',path=str(p),keep=str(keep),sha256=h,bytes=s.st_size,allocated_bytes=s.st_blocks*512)
    tmp=p.with_name(p.name+'.unify-link-'+str(os.getpid()));assert not tmp.exists()
    os.link(keep,tmp);os.replace(tmp,p)
    if s.st_nlink==1:released+=s.st_blocks*512
    count+=1
   else:seen[key]=p
  p.chmod(readonly)
 subprocess.run(['git','-C',str(R),'worktree','lock','--reason','Read-only research archive; current code is bc+rl_RSS',str(new)],check=True)
 assert git(new,'status','--porcelain=v1','--untracked-files=all')==status
 event(action='archive_complete',path=str(new),head=head,status_preserved=True)
 print(old.name,'released_GiB',round(released/2**30,3),flush=True)
summary=dict(archived=sum(1 for p in A.iterdir() if p.is_dir()),deduplicated_files=count,released_allocated_bytes=released,free_bytes=shutil.disk_usage(R).free,method='git worktree move + legacy symlink, private tags, tracked readonly SHA256-identical hardlinks inside archives only; unknown files and model/data payloads untouched')
(O/'archive_final_tree_summary.json').write_text(json.dumps(summary,indent=2));print(summary,flush=True)
